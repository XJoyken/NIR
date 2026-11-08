"""
NIR Decision Diffuser Model (DDM) — Constants & Data Contracts (Step 2.1).

Defines:
  - 16 Universal NPC Actions
  - 10-dimensional World & Character Game State contract
  - Conditioning vector c in R^21: [Intent(8), Sentiment(3), GameState(10)]
  - Trajectory tensor shape: (Horizon=4, ActionDim=16)
"""

from enum import IntEnum
from typing import List, Dict, Any, Union, Optional
from dataclasses import dataclass, asdict
import numpy as np
import torch


class NPCAction(IntEnum):
    IDLE = 0
    LOOK_AT_PLAYER = 1
    TALK_GESTURE = 2
    AGREE_NOD = 3
    REFUSE_DISMISS = 4
    WALK_AWAY_IGNORE = 5
    SURRENDER_COWER = 6
    STEP_BACK = 7
    APPROACH = 8
    WARN_THREATEN = 9
    READY_WEAPON = 10
    SHEATHE_WEAPON = 11
    ATTACK_PRIMARY = 12
    TAKE_COVER = 13
    FLEE = 14
    CALL_BACKUP = 15


ACTION_NAMES = [a.name for a in NPCAction]
NUM_ACTIONS = len(NPCAction)  # 16
HORIZON = 4                   # 4 tactical planning steps

# NLU canonical label order
INTENTS = [
    "farewell",
    "gratitude",
    "greeting",
    "lore",
    "other",
    "quest",
    "threat",
    "trade",
]
INTENT2ID = {name: i for i, name in enumerate(INTENTS)}
ID2INTENT = {i: name for i, name in enumerate(INTENTS)}
INTENT_DIM = len(INTENTS)  # 8

SENTIMENTS = [
    "aggressive",
    "friendly",
    "neutral",
]
SENT2ID = {name: i for i, name in enumerate(SENTIMENTS)}
ID2SENT = {i: name for i, name in enumerate(SENTIMENTS)}
SENT_DIM = len(SENTIMENTS)  # 3

STATE_DIM = 10
COND_DIM = INTENT_DIM + SENT_DIM + STATE_DIM  # 8 + 3 + 10 = 21


@dataclass
class NPCGameState:
    """
    10-dimensional Game and Character State.
    All attributes are normalized to [0.0, 1.0] or [-1.0, 1.0].
    """
    distance_to_player: float = 5.0      # meters (0 to 20m)
    npc_health: float = 100.0            # 0 to 100 HP
    player_health: float = 100.0         # 0 to 100 HP
    is_player_armed: bool = False
    is_npc_armed: bool = False
    reputation_with_player: float = 0.0  # -1.0 (mortal enemy) to +1.0 (beloved ally)
    npc_courage: float = 0.5             # 0.0 (coward) to 1.0 (berserker)
    npc_aggression: float = 0.5          # 0.0 (pacifist) to 1.0 (hostile)
    npc_sociability: float = 0.5         # 0.0 (recluse) to 1.0 (extrovert)
    in_safe_zone: bool = False           # True if inside town/guarded zone

    def to_vector(self) -> np.ndarray:
        vec = np.zeros(STATE_DIM, dtype=np.float32)
        vec[0] = np.clip(self.distance_to_player / 20.0, 0.0, 1.0)
        vec[1] = np.clip(self.npc_health / 100.0, 0.0, 1.0)
        vec[2] = np.clip(self.player_health / 100.0, 0.0, 1.0)
        vec[3] = 1.0 if self.is_player_armed else 0.0
        vec[4] = 1.0 if self.is_npc_armed else 0.0
        vec[5] = np.clip(self.reputation_with_player, -1.0, 1.0)
        vec[6] = np.clip(self.npc_courage, 0.0, 1.0)
        vec[7] = np.clip(self.npc_aggression, 0.0, 1.0)
        vec[8] = np.clip(self.npc_sociability, 0.0, 1.0)
        vec[9] = 1.0 if self.in_safe_zone else 0.0
        return vec

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "NPCGameState":
        return cls(
            distance_to_player=float(vec[0] * 20.0),
            npc_health=float(vec[1] * 100.0),
            player_health=float(vec[2] * 100.0),
            is_player_armed=bool(vec[3] > 0.5),
            is_npc_armed=bool(vec[4] > 0.5),
            reputation_with_player=float(vec[5]),
            npc_courage=float(vec[6]),
            npc_aggression=float(vec[7]),
            npc_sociability=float(vec[8]),
            in_safe_zone=bool(vec[9] > 0.5),
        )


def build_condition_vector(
    intent: Union[str, int, np.ndarray, torch.Tensor],
    sentiment: Union[str, int, np.ndarray, torch.Tensor],
    game_state: Union[NPCGameState, np.ndarray, List[float]],
) -> np.ndarray:
    """
    Builds condition vector c in R^21:
      c = [intent_onehot(8), sent_onehot(3), game_state(10)]
    """
    # Intent one-hot or prob distribution
    if isinstance(intent, str):
        i_vec = np.zeros(INTENT_DIM, dtype=np.float32)
        idx = INTENT2ID.get(intent.lower(), INTENT2ID["other"])
        i_vec[idx] = 1.0
    elif isinstance(intent, int):
        i_vec = np.zeros(INTENT_DIM, dtype=np.float32)
        i_vec[intent] = 1.0
    elif isinstance(intent, (np.ndarray, torch.Tensor)):
        i_vec = np.asarray(intent, dtype=np.float32).flatten()
        assert len(i_vec) == INTENT_DIM, f"Expected intent dim {INTENT_DIM}, got {len(i_vec)}"
    else:
        raise TypeError(f"Invalid intent type: {type(intent)}")

    # Sentiment one-hot or prob distribution
    if isinstance(sentiment, str):
        s_vec = np.zeros(SENT_DIM, dtype=np.float32)
        idx = SENT2ID.get(sentiment.lower(), SENT2ID["neutral"])
        s_vec[idx] = 1.0
    elif isinstance(sentiment, int):
        s_vec = np.zeros(SENT_DIM, dtype=np.float32)
        s_vec[sentiment] = 1.0
    elif isinstance(sentiment, (np.ndarray, torch.Tensor)):
        s_vec = np.asarray(sentiment, dtype=np.float32).flatten()
        assert len(s_vec) == SENT_DIM, f"Expected sent dim {SENT_DIM}, got {len(s_vec)}"
    else:
        raise TypeError(f"Invalid sentiment type: {type(sentiment)}")

    # Game state vector
    if isinstance(game_state, NPCGameState) or hasattr(game_state, "to_vector"):
        g_vec = game_state.to_vector()
    else:
        g_vec = np.asarray(game_state, dtype=np.float32).flatten()
        assert len(g_vec) == STATE_DIM, f"Expected state dim {STATE_DIM}, got {len(g_vec)}"

    c = np.concatenate([i_vec, s_vec, g_vec]).astype(np.float32)
    assert len(c) == COND_DIM, f"Expected total cond dim {COND_DIM}, got {len(c)}"
    return c


def parse_condition_vector(c: np.ndarray) -> Dict[str, Any]:
    """Parses condition vector back into its constituent parts."""
    assert len(c) == COND_DIM, f"Expected cond dim {COND_DIM}, got {len(c)}"
    i_vec = c[:INTENT_DIM]
    s_vec = c[INTENT_DIM : INTENT_DIM + SENT_DIM]
    g_vec = c[INTENT_DIM + SENT_DIM :]

    top_i = int(np.argmax(i_vec))
    top_s = int(np.argmax(s_vec))

    return {
        "intent_name": ID2INTENT[top_i],
        "intent_prob": float(i_vec[top_i]),
        "sentiment_name": ID2SENT[top_s],
        "sentiment_prob": float(s_vec[top_s]),
        "game_state": NPCGameState.from_vector(g_vec),
    }

