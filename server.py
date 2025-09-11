from flask import Flask, jsonify, request, send_from_directory
import time
from pathlib import Path as _UnusedPath  # removed environment-selection Path usage; kept alias to avoid accidental refactor needs
from typing import Dict, Any, List
import numpy as np
import json
import os
from datetime import datetime

from env2 import JambEnv
from DecisionWrapperEnv import DecisionWrapperEnv
from CustomObservationWrapper import CustomObservationWrapper
from BetterObservation import BetterObservationWrapper
from best_dice_keep import best_dice_keep_expected_rewards

# Try to import torch for tensor conversion (optional)
try:
    import torch as th
    TORCH_AVAILABLE = True
except ImportError:
    th = None
    TORCH_AVAILABLE = False

# =============================================================================
# Jamb Game Server with Regular Model Support
# =============================================================================
# This server supports regular RL models:
#
# 1. Regular RL Models (/api/models/*):
#    - PPO, A2C, MaskablePPO models from stable-baselines3/sb3_contrib
#    - Standard model loading, prediction, and management
#
# Each model type has its own:
# - Selection/loading functions
# - Prediction functions
# - State management
# =============================================================================

app = Flask(__name__, static_folder='frontend')

# Single canonical environment (Discrete action space) with manual rolling
base_env = JambEnv(auto_roll=False)
env = BetterObservationWrapper(base_env)
action_history: List[Dict[str, Any]] = []  # store recent actions
MAX_HISTORY = 100

# Decision model support
selected_decision_model = None
decision_wrapper = None

# Helper: serialize numpy / complex structures

def _to_py(x):
    if isinstance(x, dict):
        return {k: _to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_py(v) for v in x]
    if hasattr(x, 'tolist'):
        try:
            return x.tolist()
        except Exception:
            pass
    return x

# Decode a flat integer action using env._transform_action

def decode_action(a: int) -> Dict[str, Any]:
    sc_name, cat_name, sc_idx, cat_idx = env.unwrapped._transform_action(int(a))
    return {
        'action': int(a),
        'scorecard_idx': int(sc_idx),
        'category_idx': int(cat_idx),
        'scorecard_name': sc_name,
        'category_name': cat_name,
    }

# Build allowed actions list from observation (possible_scores + scorecards)

def build_allowed_actions(obs: Dict[str, Any]) -> List[Dict[str, Any]]:
    possible = obs['possible_scores']  # shape (num_scorecards, num_categories)
    scored = obs['scorecards']         # filled values (-1 if empty)
    allowed: List[Dict[str, Any]] = []
    for sc_idx in range(env.unwrapped.num_scorecards):
        for cat_idx in range(env.unwrapped.num_categories):
            # allowed if possible_scores > -1 and not already filled (scorecards == -1)
            if possible[sc_idx][cat_idx] > -1 and scored[sc_idx][cat_idx] == -1:
                flat = sc_idx * env.unwrapped.num_categories + cat_idx
                dec = decode_action(flat)
                dec['possible_score'] = int(possible[sc_idx][cat_idx])
                allowed.append(dec)
    return allowed

# Record action history entry

def record_action(action_int: int, reward: int, obs_before, obs_after):
    entry = {
        'ts': int(time.time()*1000),
        'action_int': int(action_int),
        'decoded': decode_action(action_int),
        'reward': int(reward),
        'roll_count_after': env.unwrapped.game.dice.roll_count,
        'dice_after': env.unwrapped.game.dice.values[:],
        'obs_before': _to_py(obs_before),
        'obs_after': _to_py(obs_after),
    }
    action_history.append(entry)
    if len(action_history) > MAX_HISTORY:
        del action_history[:-MAX_HISTORY]

# Static frontend
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('frontend', filename)

@app.route('/api/reset', methods=['POST'])
def api_reset():
    obs,_ = env.reset()
    obs = base_env._get_obs()  # Use original observation for frontend
    action_history.clear()
    return jsonify({'status':'ok', 'observation': _to_py(obs)})

@app.route('/api/state', methods=['GET'])
def api_state():
    obs = base_env._get_obs()  # Use original observation for frontend
    allowed = build_allowed_actions(obs)
    done = all(sc.completed for sc in base_env.unwrapped.game.scorecards.values())

    # Build scorecards mapping similar to legacy server so frontend rendering works
    scorecards = {}
    chosen = {}
    print(f"DEBUG: Building scorecards from {len(env.unwrapped.game.scorecards)} scorecards")
    for name, sc in env.unwrapped.game.scorecards.items():
        print(f"DEBUG: Processing scorecard '{name}': {type(sc)}")
        sc_vals = {k: (v.value if v.value is not None else None) for k, v in sc.categories.items()}
        # include sums computed by the scorecard (may be None)
        sc_vals["sum1"] = getattr(sc, 'sum1', None)
        sc_vals["sum2"] = getattr(sc, 'sum2', None)
        sc_vals["sum3"] = getattr(sc, 'sum3', None)
        scorecards[name] = sc_vals
        chosen[name] = getattr(sc, '_chosen', None)
        print(f"DEBUG: Added scorecard '{name}' with {len(sc_vals)} categories")
    
    print(f"DEBUG: Final scorecards keys: {list(scorecards.keys())}")
    print(f"DEBUG: Scorecards data: {scorecards}")

    # action masks and action_space info for frontend debug/formatting
    try:
        masks = env.action_masks()
    except Exception:
        masks = None
    try:
        # describe action_space minimally without assuming attribute names
        n = getattr(getattr(env, 'action_space', None), 'n', None)
        action_space_info = n if n is not None else str(getattr(env, 'action_space', None))
    except Exception:
        action_space_info = str(getattr(env, 'action_space', None))

    state = {
        'dice': _to_py(env.unwrapped.game.dice.values),
        'roll_count': int(env.unwrapped.game.dice.roll_count),
        'scorecards': _to_py(scorecards),
        'chosen': _to_py(chosen),
        'observation': _to_py(obs),
        # expose the masks summary and full action_space for frontend display
        'action_masks': _to_py(masks),
        'action_space': _to_py(action_space_info),
        'allowed_actions': allowed,
        'choose_locked': int(obs.get('choose_locked', 0)),
        'done': done,
        'action_history': action_history[-50:],
        # models list and selected model
        'models': list_models(),
        'selected_model': selected_model,
        'decision_models': list_decision_models(),
        'selected_decision_model': selected_decision_model,
    }
    return jsonify(_to_py(state))

@app.route('/api/roll', methods=['POST'])
def api_roll():
    data = request.get_json() or {}
    keep = data.get('keep') or [False]*5
    if len(keep) != 5:
        return jsonify({'error': 'keep must be length 5'}), 400
    try:
        obs_before = base_env._get_obs()  # Use original
        obs_after = env.unwrapped.manual_roll(keep)
        obs_after = base_env._get_obs()  # Use original for response
        # Record pseudo action_type roll with sentinel action -1 (not a scoring action)
        entry = {
            'ts': int(time.time()*1000),
            'action_int': None,
            'decoded': {'type': 'roll', 'keep': keep},
            'reward': 0,
            'roll_count_after': env.unwrapped.game.dice.roll_count,
            'dice_after': env.unwrapped.game.dice.values[:],
            'obs_before': _to_py(obs_before),
            'obs_after': _to_py(obs_after),
        }
        action_history.append(entry)
        if len(action_history) > MAX_HISTORY:
            del action_history[:-MAX_HISTORY]
        return jsonify({
            'dice': env.unwrapped.game.dice.values,
            'roll_count': env.unwrapped.game.dice.roll_count,
            'observation': _to_py(obs_after),
            'allowed_actions': build_allowed_actions(obs_after),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/choose', methods=['POST'])
def api_choose():
    data = request.get_json() or {}
    category = data.get('category')  # name within choose scorecard
    if not category:
        return jsonify({'error': 'category required'}), 400
    try:
        obs_before = base_env._get_obs()  # Use original
        # Determine indices
        choose_idx = list(env.unwrapped.game.scorecards.keys()).index('choose')
        cat_idx = list(env.unwrapped.game.scorecards['choose'].categories.keys()).index(category)
        action_int = choose_idx * env.unwrapped.num_categories + cat_idx
        obs_after, reward, done, _, info = env.step(action_int)
        obs_after = base_env._get_obs()  # Use original for response
        record_action(action_int, reward, obs_before, obs_after)
        return jsonify({'status':'chosen', 'reward': reward, 'action': decode_action(action_int), 'observation': _to_py(obs_after), 'done': done})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/score', methods=['POST'])
def api_score():
    data = request.get_json() or {}
    # Accept either direct action int or scorecard/category names
    action_int = data.get('action')
    if action_int is None:
        scorecard = data.get('scorecard')
        category = data.get('category')
        if not scorecard or not category:
            return jsonify({'error': 'Provide action OR (scorecard & category).'}), 400
        try:
            sc_idx = list(env.unwrapped.game.scorecards.keys()).index(scorecard)
            cat_idx = list(env.unwrapped.game.scorecards[scorecard].categories.keys()).index(category)
            action_int = sc_idx * env.unwrapped.num_categories + cat_idx
        except ValueError:
            return jsonify({'error': 'Invalid scorecard/category'}), 400
    try:
        action_int = int(action_int)
        obs_before = base_env._get_obs()  # Use original
        obs_after, reward, done, _, info = env.step(action_int)
        obs_after = base_env._get_obs()  # Use original for response
        record_action(action_int, reward, obs_before, obs_after)
        return jsonify({'scored': int(reward), 'action': decode_action(action_int), 'observation': _to_py(obs_after), 'done': done})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/allowed', methods=['GET'])
def api_allowed():
    obs = base_env._get_obs()  # Use original
    return jsonify({'allowed_actions': build_allowed_actions(obs)})

@app.route('/api/preview', methods=['GET'])
def api_preview():
    """Return computed score for each category for each scorecard without modifying state."""
    try:
        preview = {}
        for name, sc in env.unwrapped.game.scorecards.items():
            preview[name] = {}
            for cat in sc.categories.keys():
                try:
                    preview[name][cat] = sc.score(cat, env.unwrapped.game.dice)
                except Exception:
                    preview[name][cat] = None
        return jsonify(_to_py(preview))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/save_scoreboard', methods=['POST'])
def api_save_scoreboard():
    """Save the current game's scoreboard to a JSON file for analysis."""
    try:
        # Check if game is completed
        if not all(sc.completed for sc in env.unwrapped.game.scorecards.values()):
            return jsonify({'error': 'Game not completed yet'}), 400
        
        # Create saved_games folder if it doesn't exist
        folder = 'saved_games'
        os.makedirs(folder, exist_ok=True)
        
        # Collect scoreboard data
        data = {
            'timestamp': datetime.now().isoformat(),
            'selected_model': selected_model,
            'scorecards': {},
            'totals': {}
        }
        
        total_score = 0
        for name, sc in env.unwrapped.game.scorecards.items():
            sc_data = {}
            for cat_name, cat_obj in sc.categories.items():
                sc_data[cat_name] = cat_obj.value
            
            # Add sums
            sc_data['sum1'] = getattr(sc, 'sum1', None)
            sc_data['sum2'] = getattr(sc, 'sum2', None)
            sc_data['sum3'] = getattr(sc, 'sum3', None)
            sc_data['total'] = sc_data['sum1'] + sc_data['sum2'] + sc_data['sum3'] if sc_data['sum1'] is not None and sc_data['sum2'] is not None and sc_data['sum3'] is not None else None
            
            data['scorecards'][name] = sc_data
            
            # Calculate scorecard total for verification
            sc_total = (sc_data['sum1'] or 0) + (sc_data['sum2'] or 0) + (sc_data['sum3'] or 0)
            data['totals'][name] = sc_total
            total_score += sc_total
        
        data['grand_total'] = total_score
        
        # Save to file with timestamp
        filename = f"{folder}/game_{int(datetime.now().timestamp())}.json"
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        return jsonify({
            'status': 'saved',
            'filename': filename,
            'total_score': total_score
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Models management: list and select .zip models from models/ directory
MODELS_DIR = _UnusedPath("models")
selected_model = None  # store selected model filename (basename)

# Lazy-loaded model cache
loaded_model = None
loaded_model_path = None
loaded_model_algo = None


def list_models():
    """Return list of available model filenames in MODELS_DIR.

    This now searches recursively (including subdirectories) and returns
    paths relative to MODELS_DIR (POSIX-style) so frontend can select files
    present in subfolders (e.g. 'specialists/upper_up.zip').
    """
    try:
        if not MODELS_DIR.exists():
            return []
        files = []
        # Walk the models directory recursively to include subfolders
        for p in MODELS_DIR.rglob('*'):
            if p.is_file() and p.suffix.lower() in ('.zip', '.pkl', '.pt', '.model', '.sav'):
                try:
                    rel = p.relative_to(MODELS_DIR).as_posix()
                except Exception:
                    rel = p.name
                files.append(rel)
        return sorted(files)
    except Exception:
        return []


def list_decision_models():
    """Return list of available decision model filenames."""
    try:
        path = MODELS_DIR / "specialists" / "decision_model.zip"
        if path.exists():
            return ["specialists/decision_model.zip"]
        return []
    except Exception:
        return []


# =============================================================================
# Regular Model Functions - Cleaned up from Decision Policy mixing
# =============================================================================


def _try_load_model(name):
    """Try to load a model by filename from MODELS_DIR. Returns (model, algo_name) or (None, None) on failure."""
    path = MODELS_DIR / name
    if not path.exists():
        return None, None

    # Check if this is a meta model
    is_meta = 'meta' in str(name).lower()

    # 1) try stable-baselines3 PPO and A2C if available
    try:
        import importlib
        sb3 = importlib.import_module('stable_baselines3')
        for algo_name in ('PPO', 'A2C'):
            try:
                Algo = getattr(sb3, algo_name)
                m = Algo.load(str(path))
                print(f"DEBUG: Successfully loaded {algo_name} model: {type(m)}")
                return m, f"{algo_name.lower()}_meta" if is_meta else algo_name.lower()
            except Exception:
                continue
    except Exception:
        pass

    # 2) try sb3_contrib MaskablePPO if available
    try:
        import importlib
        contrib = importlib.import_module('sb3_contrib')
        if hasattr(contrib, 'MaskablePPO'):
            try:
                Maskable = getattr(contrib, 'MaskablePPO')
                m = Maskable.load(str(path))
                print(f"DEBUG: Successfully loaded MaskablePPO model: {type(m)}")
                return m, f"maskableppo_meta" if is_meta else 'maskableppo'
            except Exception:
                pass
    except Exception:
        pass

    # 3) try joblib
    try:
        import joblib
        m = joblib.load(str(path))
        print(f"DEBUG: Successfully loaded joblib model: {type(m)}")
        return m, 'joblib'
    except Exception:
        pass

    # 4) try dill
    try:
        import dill
        with open(path, 'rb') as f:
            m = dill.load(f)
        print(f"DEBUG: Successfully loaded dill model: {type(m)}")
        return m, 'dill'
    except Exception:
        pass

    # 5) try torch
    try:
        import torch
        m = torch.load(str(path), map_location='cpu')
        print(f"DEBUG: Successfully loaded torch model: {type(m)}")
        return m, 'torch'
    except Exception:
        pass

    # 6) fallback to pickle
    try:
        import pickle
        with open(path, 'rb') as f:
            m = pickle.load(f)
        print(f"DEBUG: Successfully loaded pickle model: {type(m)}")
        return m, 'pickle'
    except Exception:
        return None, None


def _ensure_model_loaded():
    """Load the currently selected model if not already loaded."""
    global loaded_model, loaded_model_path, selected_model, loaded_model_algo
    if not selected_model:
        return None, "no model selected"

    # Regular model loading logic (no more decision policy mixing)
    model_path = MODELS_DIR / selected_model
    if not model_path.exists():
        loaded_model = None
        loaded_model_path = None
        loaded_model_algo = None
        return None, f"model file not found: {model_path}"
    if loaded_model is not None and loaded_model_path == model_path:
        return loaded_model, None
    m, algo = _try_load_model(selected_model)
    if m is None:
        loaded_model = None
        loaded_model_path = None
        loaded_model_algo = None
        return None, f"failed to load model '{selected_model}'"

    print(f"DEBUG: Loaded model type: {type(m)}")
    print(f"DEBUG: Loaded model algo: {algo}")
    print(f"DEBUG: Model has predict method: {hasattr(m, 'predict')}")
    if hasattr(m, 'observation_space'):
        print(f"DEBUG: Model observation space: {m.observation_space}")
        if hasattr(m.observation_space, 'shape'):
            print(f"DEBUG: Model observation space shape: {m.observation_space.shape}")
        # Print detailed Dict space information
        from gymnasium import spaces
        if isinstance(m.observation_space, spaces.Dict):
            print(f"DEBUG: Dict observation space details:")
            for key, space in m.observation_space.spaces.items():
                print(f"DEBUG:   {key}: {space}, shape: {getattr(space, 'shape', 'no shape')}")
        if hasattr(m, 'policy') and hasattr(m.policy, 'observation_space'):
            print(f"DEBUG: Policy observation space: {m.policy.observation_space}")
            if isinstance(m.policy.observation_space, spaces.Dict):
                print(f"DEBUG: Policy Dict observation space details:")
                for key, space in m.policy.observation_space.spaces.items():
                    print(f"DEBUG:   {key}: {space}, shape: {getattr(space, 'shape', 'no shape')}")

    loaded_model = m
    loaded_model_path = model_path
    loaded_model_algo = algo

    return loaded_model, None


def _prepare_obs_for_model(obs):
    """Convert env observation dict into 2D numpy array shape (1,-1) similar to legacy server."""
    if obs is None:
        return None
    
    # obs may contain dice_count, or dice, roll_count, scorecards (2D), choose_locked
    dice = obs.get('dice_count')
    if dice is None:
        dice = obs.get('dice')
    if dice is None:
        dice = []
    roll_count = obs.get('roll_count', 0)
    scorecards = obs.get('scorecards')
    if scorecards is None:
        scorecards = []
    choose_locked = obs.get('choose_locked', 0)
    
    print(f"DEBUG: dice type: {type(dice)}, value: {dice}")
    print(f"DEBUG: roll_count: {roll_count}")
    print(f"DEBUG: scorecards type: {type(scorecards)}, value: {scorecards}")
    print(f"DEBUG: choose_locked: {choose_locked}")
    
    vec = []
    try:
        for v in dice:
            vec.append(int(v))
    except Exception as e:
        print(f"DEBUG: Error processing dice: {e}")
        pass
    vec.append(int(roll_count))
    try:
        for row in scorecards:
            for x in row:
                vec.append(int(x))
    except Exception as e:
        print(f"DEBUG: Error processing scorecards 2D: {e}")
        if isinstance(scorecards, (list, tuple)):
            try:
                for x in scorecards:
                    vec.append(int(x))
            except Exception as e2:
                print(f"DEBUG: Error processing scorecards 1D: {e2}")
                pass
    vec.append(int(choose_locked))
    
    print(f"DEBUG: Final vector length: {len(vec)}, content: {vec}")
    
    import numpy as _np
    try:
        arr = _np.array(vec, dtype=float).reshape(1, -1)
        print(f"DEBUG: Final array shape: {arr.shape}")
        return arr
    except Exception as e:
        print(f"DEBUG: Error creating numpy array: {e}")
        return None


def _get_action_mask_from_env():
    try:
        m = env.action_masks()
    except Exception:
        return None
    try:
        parts = [np.asarray(x).reshape(-1) for x in m]
        if parts:
            return np.concatenate(parts)
    except Exception:
        try:
            return np.asarray(m).reshape(-1)
        except Exception:
            return None
    return None


@app.route('/api/models/reload', methods=['POST'])
def api_models_reload():
    """Force reload the currently selected model."""
    global loaded_model, loaded_model_path, loaded_model_algo

    if not selected_model:
        return jsonify({"error": "no model selected"}), 400

    # Clear all cached models
    loaded_model = None
    loaded_model_path = None
    loaded_model_algo = None

    # Try to reload
    m, err = _ensure_model_loaded()
    if m is None:
        return jsonify({"error": f"failed to reload model: {err}"}), 400

    return jsonify({"message": f"model '{selected_model}' reloaded successfully"})


@app.route('/api/models/select', methods=['POST'])
def api_models_select():
    global selected_model, loaded_model, loaded_model_path, loaded_model_algo
    data = request.get_json() or {}
    name = data.get('name')
    index = data.get('index')

    # Regular model selection
    files = list_models()
    if name is None and index is None:
        return jsonify({"error": "name or index required"}), 400
    if index is not None:
        try:
            idx = int(index)
        except Exception:
            return jsonify({"error": "invalid index"}), 400
        if idx < 0 or idx >= len(files):
            return jsonify({"error": "index out of range"}), 400
        selected_model = files[idx]
    else:
        if name not in files:
            return jsonify({"error": "model not found"}), 400
        selected_model = name

    # Clear any previously loaded model so it will be reloaded lazily
    loaded_model = None
    loaded_model_path = None
    loaded_model_algo = None

    # Attempt load now
    try:
        m, err = _ensure_model_loaded()
    except Exception as e:
        print("DEBUG: Exception in _ensure_model_loaded:", repr(e))
        import traceback
        traceback.print_exc()
        selected_model = None
        return jsonify({"error": f"exception during model loading: {str(e)}"}), 400
    
    if m is None:
        selected_model = None
        return jsonify({"error": f"failed to load model: {err}"}), 400
    return jsonify({"selected": selected_model})


@app.route('/api/decision_models/select', methods=['POST'])
def api_decision_models_select():
    global selected_decision_model, decision_wrapper
    data = request.get_json() or {}
    name = data.get('name')

    if not name:
        return jsonify({"error": "name required"}), 400

    files = list_decision_models()
    if name not in files:
        return jsonify({"error": "decision model not found"}), 400

    selected_decision_model = name

    # Create decision wrapper
    try:
        decision_wrapper = DecisionWrapperEnv(env, specialists_path="specialists", use_decision_model=True)
    except Exception as e:
        print(f"DEBUG: Failed to create DecisionWrapperEnv: {str(e)}")
        import traceback
        traceback.print_exc()
        selected_decision_model = None
        return jsonify({"error": f"failed to load decision model: {str(e)}"}), 400

    return jsonify({"selected": selected_decision_model})


@app.route('/api/predict', methods=['GET'])
def api_predict():
    # Check for decision model first
    if decision_wrapper:
        try:
            print(f"DEBUG: Using decision_wrapper for prediction")
            
            # Get all specialists predictions first
            all_specialists_predictions = decision_wrapper.get_all_specialists_predictions()
            print(f"DEBUG: All specialists predictions: {all_specialists_predictions}")
            
            # Use decision wrapper to predict
            actual_action = decision_wrapper.action(0)  # dummy action, since it uses decision model
            
            # Convert numpy array to Python int if necessary
            if hasattr(actual_action, 'item'):
                actual_action = actual_action.item()
            elif isinstance(actual_action, np.ndarray):
                actual_action = int(actual_action)
            
            decoded = env.unwrapped._transform_action(actual_action)
            
            # Convert numpy types to Python types for JSON serialization
            if isinstance(decoded, tuple):
                decoded = tuple(int(x) if hasattr(x, 'item') else x for x in decoded)
            elif hasattr(decoded, 'item'):
                decoded = decoded.item()
            
            # Ensure all elements are JSON serializable
            decoded = _to_py(decoded)
            
            # Get roll suggestion with expected rewards
            try:
                dice_count = env.unwrapped.game.dice.count()
                category_idx = decoded[3]  # category_idx is fourth element
                expected_rewards = best_dice_keep_expected_rewards(dice_count, category_idx)
                
                # Get top 5 dice keep options with their expected rewards
                top_5_keep_options = sorted(expected_rewards.items(), key=lambda x: x[1], reverse=True)[:5]
                dice_keep = {
                    "best": list(top_5_keep_options[0][0]),  # Convert tuple to list
                    "top_5": [
                        {
                            "keep": list(keep_tuple),  # Convert tuple to list
                            "expected_reward": float(reward)
                        }
                        for keep_tuple, reward in top_5_keep_options
                    ]
                }
            except Exception as e:
                print(f"DEBUG: Failed to get dice keep suggestions: {e}")
                dice_keep = None
            
            # Get decision model prediction to find which specialist was selected
            obs = env._get_obs()
            decision_action, _ = decision_wrapper.decision_model.predict(obs, deterministic=True, action_masks=env.unwrapped.action_masks())
            selected_specialist = decision_wrapper.specialist_names[decision_action]
            
            # Convert all specialists predictions to Python types
            specialists_predictions_py = {}
            for specialist_name, pred in all_specialists_predictions.items():
                if hasattr(pred, 'item'):
                    specialists_predictions_py[specialist_name] = pred.item()
                elif isinstance(pred, np.ndarray):
                    specialists_predictions_py[specialist_name] = int(pred)
                else:
                    specialists_predictions_py[specialist_name] = pred
            
            # Decode specialists predictions
            specialists_decoded = {}
            for specialist_name, action_int in specialists_predictions_py.items():
                try:
                    sc_name, cat_name, _, _ = env.unwrapped._transform_action(action_int)
                    specialists_decoded[specialist_name] = {"scorecard": sc_name, "category": cat_name}
                except Exception as e:
                    specialists_decoded[specialist_name] = {"error": str(e)}
            
            meta = {"name": selected_decision_model, "selected_specialist": selected_specialist} if selected_decision_model else None
            
            return jsonify({
                "prediction": actual_action,
                "decoded": decoded,
                "dice_keep": dice_keep,
                "action_probabilities": None,  # Decision models don't provide probabilities directly
                "model_meta": meta,
                "specialists_predictions": specialists_decoded,
            })
        except Exception as e:
            print(f"DEBUG: Decision model prediction failed with exception: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"Decision model prediction failed: {str(e)}", "prediction": None, "action_probabilities": None, "model_meta": None}), 500

    # Fallback to regular model
    m, err = _ensure_model_loaded()
    if m is None:
        return jsonify({"error": err, "prediction": None, "action_probabilities": None, "model_meta": None}), 400

    # Prepare observation from current env state (serialized)
    obs_raw = env._get_obs()
    
    # Check if model expects Dict observation space
    from gymnasium import spaces
    if hasattr(m, 'observation_space') and isinstance(m.observation_space, spaces.Dict):
        obs = obs_raw  # Keep as dict for Dict spaces
        print(f"API PREDICT: Using dict observation for Dict space")
    else:
        obs = _prepare_obs_for_model(obs_raw)  # Flatten for Box spaces
        if obs is None:
            return jsonify({"error": "Failed to prepare observation for model", "prediction": None, "action_probabilities": None, "model_meta": None}), 400
    
    print(f"API PREDICT: obs type: {type(obs)}, shape: {obs.shape if hasattr(obs, 'shape') else 'no shape'}")
    
    # Check if the size matches what the model expects
    if hasattr(m, 'observation_space') and hasattr(m.observation_space, 'shape') and m.observation_space.shape is not None:  # type: ignore
        expected_size = np.prod(m.observation_space.shape)  # type: ignore
        actual_size = np.prod(obs.shape) if hasattr(obs, 'shape') else len(obs) if hasattr(obs, '__len__') else 0
        print(f"API PREDICT: expected obs size: {expected_size}, actual: {actual_size}")
        if expected_size != actual_size:
            print(f"API PREDICT: Size mismatch! This might cause prediction errors.")
    
    # Ensure observation is in the right shape for the model
    if hasattr(m, 'observation_space') and hasattr(m.observation_space, 'shape') and m.observation_space.shape is not None:  # type: ignore
        expected_shape = m.observation_space.shape  # type: ignore
        print(f"API PREDICT: model obs space: {m.observation_space}")  # type: ignore
        print(f"API PREDICT: expected shape: {expected_shape}, current shape: {obs.shape if hasattr(obs, 'shape') else 'no shape'}")
        
        # Check observation space type
        from gymnasium import spaces
        if isinstance(m.observation_space, spaces.Box):  # type: ignore
            print("API PREDICT: Model expects Box observation space")
            if not isinstance(obs, np.ndarray):
                print(f"API PREDICT: Warning - obs is {type(obs)} but model expects numpy array")
        elif isinstance(m.observation_space, spaces.Dict):  # type: ignore
            print("API PREDICT: Model expects Dict observation space")
            if not isinstance(obs, dict):
                print(f"API PREDICT: Warning - obs is {type(obs)} but model expects dict")
        
        if len(expected_shape) == 2 and hasattr(obs, 'shape') and len(obs.shape) == 1:
            obs = obs.reshape(1, -1)
            print(f"API PREDICT: reshaped obs to 2D: {obs.shape}")
        elif len(expected_shape) == 1 and hasattr(obs, 'shape') and len(obs.shape) == 2:
            obs = obs.flatten()
            print(f"API PREDICT: flattened obs to 1D: {obs.shape}")
    
    # Check if the size matches what the model expects
    if hasattr(m, 'observation_space') and hasattr(m.observation_space, 'shape') and m.observation_space.shape is not None:  # type: ignore
        expected_size = np.prod(m.observation_space.shape)  # type: ignore
        actual_size = np.prod(obs.shape) if hasattr(obs, 'shape') else len(obs) if hasattr(obs, '__len__') else 0
        print(f"API PREDICT: expected obs size: {expected_size}, actual: {actual_size}")
        if expected_size != actual_size:
            print(f"API PREDICT: Size mismatch! This might cause prediction errors.")
    
    # Call model.predict or model callable and log outputs
    try:
        action_masks = env.unwrapped.action_masks()
        raw_out = m.predict(obs, action_masks=action_masks, deterministic=True)  # Use deterministic predictions
    except Exception as e:
        print("API PREDICT: model prediction raised:", repr(e))
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e), "prediction": None, "action_probabilities": None, "model_meta": None}), 500

    # Try to get probability distribution for all actions
    action_probabilities = None
    try:
        # For SB3 models, try to get action probabilities
        if hasattr(m, 'policy') and hasattr(m.policy, 'get_distribution') and hasattr(m.policy, 'obs_to_tensor'):
            print("API PREDICT: Attempting to get action probabilities from policy")

            # Use the model's own obs_to_tensor method for proper formatting
            obs_tensor = m.policy.obs_to_tensor(obs)[0]

            with th.no_grad():
                distribution = m.policy.get_distribution(obs_tensor)

                # Get probabilities
                if hasattr(distribution.distribution, 'probs'):
                    # For discrete action spaces - full probability distribution
                    probs = distribution.distribution.probs
                    if hasattr(probs, 'cpu'):
                        probs = probs.cpu()
                    if hasattr(probs, 'numpy'):
                        probs = probs.numpy()
                    elif hasattr(probs, 'detach'):
                        probs = probs.detach().numpy()

                    # Convert to list and handle nested structure
                    if hasattr(probs, 'tolist'):
                        action_probabilities = probs.tolist()
                    else:
                        action_probabilities = probs

                    # Handle nested list structure (unwrap if necessary)
                    if isinstance(action_probabilities, list) and len(action_probabilities) == 1 and isinstance(action_probabilities[0], list):
                        action_probabilities = action_probabilities[0]

                    print(f"API PREDICT: Got action probabilities: {len(action_probabilities)} actions")

                    # Decode each action and create detailed probability list
                    decoded_probabilities = []
                    for action_idx, probability in enumerate(action_probabilities):
                        try:
                            # Decode the action using the environment's transform method
                            decoded_action = env.unwrapped._transform_action(action_idx)
                            # Convert numpy types to Python types for JSON serialization
                            if isinstance(decoded_action, tuple):
                                decoded_action = tuple(int(x) if hasattr(x, 'item') else x for x in decoded_action)
                            elif hasattr(decoded_action, 'item'):
                                decoded_action = decoded_action.item()

                            decoded_probabilities.append({
                                'action_index': action_idx,
                                'decoded_action': decoded_action,
                                'probability': float(probability)
                            })
                        except Exception as decode_e:
                            print(f"API PREDICT: Failed to decode action {action_idx}: {decode_e}")
                            decoded_probabilities.append({
                                'action_index': action_idx,
                                'decoded_action': f"action_{action_idx}",
                                'probability': float(probability)
                            })

                    # Sort by probability (highest first) and take top 10 for readability
                    decoded_probabilities.sort(key=lambda x: x['probability'], reverse=True)
                    action_probabilities = decoded_probabilities[:10]  # Return top 10 most probable actions

                    # Apply action masks to filter out invalid actions
                    if action_masks is not None:
                        try:
                            # Convert action_masks to numpy array if it's not already
                            if hasattr(action_masks, 'tolist'):
                                mask_array = np.array(action_masks)
                            else:
                                mask_array = action_masks

                            print(f"API PREDICT: Applying action mask with {np.sum(mask_array)} valid actions out of {len(mask_array)}")

                            # Filter to only include valid actions (where mask is True)
                            valid_probabilities = []
                            for prob_item in decoded_probabilities:
                                action_idx = prob_item['action_index']
                                if action_idx < len(mask_array) and mask_array[action_idx]:
                                    valid_probabilities.append(prob_item)

                            # Renormalize probabilities to sum to 1
                            if valid_probabilities:
                                total_prob = sum(p['probability'] for p in valid_probabilities)
                                if total_prob > 0:
                                    for prob_item in valid_probabilities:
                                        prob_item['probability'] = prob_item['probability'] / total_prob

                                action_probabilities = valid_probabilities[:10]  # Return top 10 valid actions
                                print(f"API PREDICT: After masking, {len(valid_probabilities)} valid actions remain")
                            else:
                                print("API PREDICT: No valid actions found after applying mask")

                        except Exception as mask_e:
                            print(f"API PREDICT: Failed to apply action mask: {mask_e}")
                            # Fall back to unmasked probabilities
                            action_probabilities = decoded_probabilities[:10]

                else:
                    print("API PREDICT: Model has continuous action space, no discrete probabilities available")

        # For models with predict_proba method
        elif hasattr(m, 'predict_proba'):
            print("API PREDICT: Using predict_proba method")
            probs = m.predict_proba(obs)
            if hasattr(probs, 'cpu'):
                probs = probs.cpu()
            if hasattr(probs, 'numpy'):
                probs = probs.numpy()
            elif hasattr(probs, 'detach'):
                probs = probs.detach().numpy()
            action_probabilities = probs.tolist() if hasattr(probs, 'tolist') else probs
            print(f"API PREDICT: Got action probabilities via predict_proba: {len(action_probabilities)} actions")

        # Apply action masks to probabilities if available
        if action_probabilities is not None and action_masks is not None:
            try:
                # Convert action_masks to numpy array if it's not already
                if hasattr(action_masks, 'tolist'):
                    mask_array = np.array(action_masks)
                else:
                    mask_array = action_masks

                # Apply mask to probabilities (set invalid actions to 0)
                if len(action_probabilities) == len(mask_array):
                    masked_probabilities = np.array(action_probabilities) * np.array(mask_array)
                    # Renormalize to sum to 1
                    total_prob = np.sum(masked_probabilities)
                    if total_prob > 0:
                        masked_probabilities = masked_probabilities / total_prob
                    action_probabilities = masked_probabilities.tolist()
                    print(f"API PREDICT: Applied action mask to probabilities")
                else:
                    print(f"API PREDICT: Could not apply mask - shape mismatch: probs={len(action_probabilities)}, mask={len(mask_array)}")
            except Exception as mask_e:
                print(f"API PREDICT: Failed to apply action mask: {mask_e}")

    except Exception as prob_e:
        print(f"API PREDICT: Failed to get action probabilities: {prob_e}")
        import traceback
        traceback.print_exc()


    # Normalize raw_out -> act (extract first element if tuple) and convert to python types
    if isinstance(raw_out, tuple) and len(raw_out) >= 1:
        act = raw_out[0]
    else:
        act = raw_out
    pred_py = _to_py(act)

    # Try to extract a single discrete action integer when possible
    decoded = env.unwrapped._transform_action(pred_py)
    
    # Convert numpy types to Python types for JSON serialization
    if isinstance(decoded, tuple):
        decoded = tuple(int(x) if hasattr(x, 'item') else x for x in decoded)
    elif hasattr(decoded, 'item'):
        decoded = decoded.item()

    # Ensure all elements are JSON serializable
    decoded = _to_py(decoded)
    
    # lets return the dice rolls as well
    try:
        dice_count = env.unwrapped.game.dice.count()
        category_idx = decoded[3]  # category_idx is fourth element
        expected_rewards = best_dice_keep_expected_rewards(dice_count, category_idx)
        
        # Get top 5 dice keep options with their expected rewards
        top_5_keep_options = sorted(expected_rewards.items(), key=lambda x: x[1], reverse=True)[:5]
        dice_keep = {
            "best": list(top_5_keep_options[0][0]),  # Convert tuple to list
            "top_5": [
                {
                    "keep": list(keep_tuple),  # Convert tuple to list
                    "expected_reward": float(reward)
                }
                for keep_tuple, reward in top_5_keep_options
            ]
        }
        print(f"DEBUG: Dice to keep suggestions: {dice_keep}")
    except Exception as e:
        print(f"DEBUG: Failed to get dice keep suggestions: {e}")
        dice_keep = None
    
    meta = None
    try:
        if selected_model:
            # Regular model metadata
            p = MODELS_DIR / selected_model
            meta = {
                "name": selected_model, 
                "size": p.stat().st_size, 
                "mtime": int(p.stat().st_mtime)
            }
    except Exception:
        meta = {"name": selected_model} if selected_model else None

    return jsonify({
        "prediction": pred_py,
        "decoded": decoded,
        "dice_keep": dice_keep,
        "action_probabilities": action_probabilities,
        "model_meta": meta,
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=4987, debug=True)
