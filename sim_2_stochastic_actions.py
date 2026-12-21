import mesa
import random
import hashlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def _substream_seed(base_seed: int, label: str) -> int:
    """Derive a stable, well-separated sub-stream seed from a base seed and a label.

    Using base_seed+1, base_seed+2, ... for different RNG streams is unsafe once an
    experiment uses sequential base seeds across replications (e.g. base_seed + run,
    as the GUI does): stream B of replication N can collide exactly with stream A of
    replication N+1. Hashing (base_seed, label) together keeps every stream, in every
    replication, in its own well-separated region of seed space regardless of how
    base seeds are chosen.
    """
    payload = f"{base_seed}|{label}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1)

# Default coefficients for the stochastic action-selection model.
# These are modeling assumptions and are exposed in the GUI for sensitivity analysis.
DEFAULT_ACTION_PARAMS = {
    "concede_intercept": 0.30,
    "concede_trust": 1.20,
    "concede_concession": 0.80,
    "concede_gap": 0.60,
    "concede_frustration": -0.80,
    "concede_face": -0.90,
    "maintain_intercept": 0.80,
    "maintain_face": 0.50,
    "maintain_frustration": 0.30,
    "maintain_stall": -0.50,
    "maintain_trust": -0.30,
    "harden_intercept": -0.20,
    "harden_frustration": 0.90,
    "harden_face": 0.90,
    "harden_stall": 0.60,
    "harden_trust": -0.50,
    "withdraw_intercept": -2.20,
    "withdraw_frustration": 1.40,
    "withdraw_face": 1.60,
    "withdraw_stall": 1.00,
    "withdraw_trust": -0.60,
    "concession_min": 0.05,
    "concession_max": 0.20,
    "harden_min": 0.0025,
    "harden_max": 0.015,
}

# ============================================================
# 1.  Message -------------------------------------------------
# ============================================================
class Message:
    """
    Represents a message exchanged between negotiating agents.
    Messages carry content, a directness score, and an implicit signal.
    """
    def __init__(self, sender_id: int, content: str, directness_score: float, implicit_signal: str = "neutral"):
        # The unique ID of the agent who sent this message.
        self.sender_id = sender_id
        # The explicit text content of the message (e.g., an offer amount).
        self.content = content
        # A score indicating how direct or indirect the message is (0.0 = very indirect, 1.0 = very direct).
        self.directness_score = directness_score
        # A non-verbal or subtle cue conveying the sender's current emotional state or intent.
        # Examples: "conciliatory" (willing to cooperate), "firm" (standing ground), "neutral", "apologetic".
        self.implicit_signal = implicit_signal

    def __repr__(self):
        """
        Provides a string representation of the Message object for easy debugging and logging.
        """
        return (
            f"Msg(from={self.sender_id}, content='{self.content}', "
            f"directness={self.directness_score:.2f}, signal='{self.implicit_signal}')"
        )


# ============================================================
# 2.  Base Negotiator ----------------------------------------
# ============================================================
VALID_CONTEXTS = {"HC", "LC"}
VALID_ROLES = {"claimant", "grantor"}

COMPONENT_NAMES = (
    "trust_initialization",
    "concession_initialization",
    "face_pathway",
    "context_mismatch_response",
    "context_signal_response",
)

# Frozen component specifications. `full` and `communication_only` retain their
# existing meanings exactly. Add-one-back profiles start from communication_only and
# restore one component; leave-one-out profiles start from full and remove one.
# `rng_layout` preserves the initialization draw layout of the relevant anchor so a
# one-component comparison does not silently change unrelated initialization draws.
PROFILE_SPECS = {
    "full": {"rng_layout": "full", **{name: True for name in COMPONENT_NAMES}},
    "communication_only": {"rng_layout": "communication_only", **{name: False for name in COMPONENT_NAMES}},
}
for _component in COMPONENT_NAMES:
    PROFILE_SPECS[f"comm_add_{_component}"] = {
        "rng_layout": "communication_only",
        **{name: (name == _component) for name in COMPONENT_NAMES},
    }
    PROFILE_SPECS[f"full_without_{_component}"] = {
        "rng_layout": "full",
        **{name: (name != _component) for name in COMPONENT_NAMES},
    }
VALID_PROFILE_MODES = set(PROFILE_SPECS)

# Communication-only ablation parameters are defined from the existing full-profile
# distributions BEFORE inspecting ablation outcomes. The common ranges preserve the
# original width and use the midpoint of the HC/LC endpoints.
COMM_ONLY_CONCESSION_RANGE = (0.40, 0.60)
COMM_ONLY_TRUST_RANGE = (0.45, 0.65)
# For the shared mismatch response, use the midpoint of the expected HC and LC
# full-profile response strengths: HC E[face_sensitivity]=0.90, LC
# E[task_orientation]=0.70. This yields 0.115 for frustration and 0.040 for trust.
COMM_ONLY_MISMATCH_FRUSTRATION = 0.115
COMM_ONLY_MISMATCH_TRUST = 0.040


class NegotiatorAgent(mesa.Agent):
    """
    Base class for all negotiating agents. It defines common attributes and behaviors
    that all specific negotiator types (e.g., hc, lc) will inherit.
    """
    def __init__(self, unique_id: int, model: mesa.Model, initial_offer: float,
                 directness_propensity_range: tuple, concession_propensity_range: tuple,
                 trust_initial_range: tuple, context_type: str, bargaining_role: str):
        # Initialize the Mesa Agent with a unique ID and a reference to the model.
        super().__init__(unique_id, model)
        context_type = context_type.upper()
        bargaining_role = bargaining_role.lower()
        if context_type not in VALID_CONTEXTS:
            raise ValueError(f"context_type must be one of {sorted(VALID_CONTEXTS)}")
        if bargaining_role not in VALID_ROLES:
            raise ValueError(f"bargaining_role must be one of {sorted(VALID_ROLES)}")
        # Communication context and bargaining role are independent model dimensions.
        self.context_type = context_type
        self.bargaining_role = bargaining_role
        # The offer value at the start of the negotiation for this agent.
        self.initial_offer = initial_offer
        # The agent's current offer in the negotiation. This changes over time.
        self.current_offer = initial_offer
        # Stores the agent's offer from the previous turn, used to track concessions.
        self.previous_offer = initial_offer
        # The last message received from the opposing negotiator.
        self.last_received_message: Message | None = None
        # The directness score of the last message received.
        self.last_message_directness_received = 0.0

        # --- Internal States: These reflect the agent's emotional and relational status ---
        # Level of frustration experienced by the agent (0.0 = calm, 1.0 = highly frustrated).
        self.frustration_level = 0.0
        # Level of perceived "face loss" for the agent (0.0 = no loss, 1.0 = severe loss).
        # This is particularly relevant for the hc negotiator.
        self.face_loss_level = 0.0
        # The agent's trust in the opposing negotiator. Initialized randomly within a given range.
        # Uses the model's dedicated INITIALIZATION RNG stream, not the global `random` module,
        # so that (a) results are reproducible from NegotiationModel(seed=...) alone, and
        # (b) initial trait draws are never entangled with later action/mediator randomness.
        self.trust_level = model.init_rng.uniform(trust_initial_range[0], trust_initial_range[1])

        # --- Core Personality Traits: Randomized to create diverse agent behaviors ---
        # The agent's inherent tendency to communicate directly. Initialized randomly.
        self.directness_propensity = model.init_rng.uniform(directness_propensity_range[0], directness_propensity_range[1])
        # Communication compatibility is evaluated around a receiver-specific preferred
        # directness. The preference is anchored to the agent's INITIAL directness draw
        # and therefore does not drift when adaptive behavior later changes the sender's
        # current directness propensity.
        self.preferred_directness = self.directness_propensity
        # The HC and LC baseline directness supports are each 0.20 wide (HC 0.10-0.30,
        # LC 0.70-0.90). Using that width as the tolerance band is a design choice made
        # before inspecting post-refactor outcomes: ordinary baseline within-context
        # messages are compatible, while cross-context baseline messages remain outside
        # the band. No extra RNG draw is introduced, preserving the initialization stream.
        self.communication_tolerance = model.communication_tolerance
        # The agent's willingness to make concessions during the negotiation. Initialized randomly.
        self.concession_propensity = model.init_rng.uniform(concession_propensity_range[0], concession_propensity_range[1])

        # --- Negotiation Dynamics Trackers ---
        # Counts how many consecutive turns have passed without significant progress.
        self.consecutive_no_progress_turns = 0
        # The threshold for frustration or face loss beyond which the agent might declare a deadlock.
        self.deadlock_threshold = 0.8
        # Rate at which agents adjust their propensities (e.g., directness, concession) based on experience.
        self.learning_rate = 0.05

        # --- Stochastic action-selection state ---
        self.last_action = "Maintain"
        self.action_probabilities = {"Concede": 0.25, "Maintain": 0.50, "Harden": 0.20, "Withdraw": 0.05}
        # Which of this agent's OWN deadlock-threshold conditions are currently crossed.
        # Populated by update_internal_state(); aggregated at the model level (see
        # NegotiationModel.step()) so simultaneous HC/LC threshold crossings in the
        # same turn are both recorded instead of one silently overwriting the other.
        self.threshold_hit_reasons: list[str] = []

        # --- History Tracking for Memory and Analysis ---
        # List to store the history of this agent's own offers.
        self.history_offers = []
        # List to store the history of the opposing agent's offers.
        self.history_other_offers = []
        # List to store the history of all messages received by this agent.
        self.history_messages = []

    def send_message(self, recipient: "NegotiatorAgent", content: str, directness_score: float, implicit_signal: str = "neutral"):
        """
        Creates and sends a Message object to a recipient agent.
        """
        msg = Message(self.unique_id, content, directness_score, implicit_signal)
        recipient.receive_message(msg)

    def communication_mismatch(self, incoming_directness: float) -> float:
        """Return excess distance outside the receiver's accepted directness band.

        The same compatibility rule is used for HC and LC agents:
            max(0, |incoming - preferred| - tolerance)

        Context still matters downstream because HC and LC agents translate a positive
        mismatch into different psychological consequences.
        """
        incoming = min(1.0, max(0.0, float(incoming_directness)))
        preferred = min(1.0, max(0.0, float(self.preferred_directness)))
        tolerance = max(0.0, float(self.communication_tolerance))
        return max(0.0, abs(incoming - preferred) - tolerance)

    def receive_message(self, message: Message):
        """
        Processes a message received from another agent.
        Updates internal state based on the message.
        """
        self.last_received_message = message
        self.last_message_directness_received = message.directness_score
        self.history_messages.append(message) # Store message in history
        self._process_message(message) # Call abstract method for specific processing

    def _process_message(self, message: Message):
        """
        Abstract method to be implemented by child classes (hc/lc Negotiators).
        Defines how each specific type of agent reacts to a received message.
        """
        raise NotImplementedError

    def make_offer(self):
        """
        Abstract method to be implemented by child classes.
        Defines how each specific type of agent formulates and makes a new offer.
        """
        raise NotImplementedError

    def update_internal_state(self):
        """
        Updates the agent's internal emotional states based on general negotiation dynamics.
        """
        # Frustration increases if the negotiation stalls for too many turns.
        if self.consecutive_no_progress_turns > 3:
            # Frustration increases by a small, random amount.
            self.frustration_level = min(1.0, self.frustration_level + 0.05 * self.model.action_rng.random())

        # Trust slowly decays over time if there's no positive interaction (indicated by no progress).
        if self.model.current_turn % 5 == 0 and self.consecutive_no_progress_turns > 0:
            # Trust decreases by a small, random amount.
            self.trust_level = max(0.0, self.trust_level - 0.01 * self.model.action_rng.random())

    def adapt_propensities(self):
        """
        Allows agents to dynamically adjust their 'personality traits' (directness and concession)
        based on how past interactions went. This simulates learning.
        """
        # Only adapt if a message has been received to provide feedback.
        if not self.last_received_message:
            return

        # If the agent is experiencing high frustration or face loss, they consider changing their communication style.
        if self.frustration_level > 0.6 or self.face_loss_level > 0.6:
            # If the last message received was very indirect (suggesting the other party prefers indirectness),
            # this agent might try to become less direct.
            if self.last_received_message.directness_score < 0.3:
                self.directness_propensity = max(0.0, self.directness_propensity - self.learning_rate * self.model.action_rng.random())
            # If the last message received was very direct (suggesting the other party prefers directness),
            # this agent might try to become more direct.
            elif self.last_received_message.directness_score > 0.7:
                self.directness_propensity = min(1.0, self.directness_propensity + self.learning_rate * self.model.action_rng.random())

        # If the negotiation has been stalled for a prolonged period.
        if self.consecutive_no_progress_turns > 5:
            # The agent randomly decides to either try a bolder concession or become more rigid.
            if self.model.action_rng.random() < 0.5: # 50% chance to increase concession willingness
                self.concession_propensity = min(1.0, self.concession_propensity + self.learning_rate * 0.5 * self.model.action_rng.random())
            else: # 50% chance to decrease concession willingness (become more rigid)
                self.concession_propensity = max(0.0, self.concession_propensity - self.learning_rate * 0.5 * self.model.action_rng.random())

    def _softmax_action_probabilities(self, scores):
        """Convert interpretable action scores into probabilities."""
        actions = ["Concede", "Maintain", "Harden", "Withdraw"]
        values = np.array([scores[a] for a in actions], dtype=float)
        values -= values.max()
        probs = np.exp(values)
        probs /= probs.sum()
        return dict(zip(actions, probs))

    def select_action(self, face_relevant=False):
        """Sample a negotiation action from probabilities conditioned on the current state."""
        gap = self.model.current_gap() / max(self.model.issue_value, 1e-9)
        stall = min(1.0, self.consecutive_no_progress_turns / 10.0)
        face = self.face_loss_level if face_relevant else 0.0

        # Scores encode directional behavioral assumptions. Coefficients are configurable
        # through model.action_params and exposed in the GUI for sensitivity analysis.
        p = self.model.action_params
        scores = {
            "Concede": (
                p["concede_intercept"]
                + p["concede_trust"] * self.trust_level
                + p["concede_concession"] * self.concession_propensity
                + p["concede_gap"] * gap
                + p["concede_frustration"] * self.frustration_level
                + p["concede_face"] * face
            ),
            "Maintain": (
                p["maintain_intercept"]
                + p["maintain_face"] * face
                + p["maintain_frustration"] * self.frustration_level
                + p["maintain_stall"] * stall
                + p["maintain_trust"] * self.trust_level
            ),
            "Harden": (
                p["harden_intercept"]
                + p["harden_frustration"] * self.frustration_level
                + p["harden_face"] * face
                + p["harden_stall"] * stall
                + p["harden_trust"] * self.trust_level
            ),
            "Withdraw": (
                p["withdraw_intercept"]
                + p["withdraw_frustration"] * self.frustration_level
                + p["withdraw_face"] * face
                + p["withdraw_stall"] * stall
                + p["withdraw_trust"] * self.trust_level
            ),
        }
        self.action_probabilities = self._softmax_action_probabilities(scores)
        actions = list(self.action_probabilities)
        weights = [self.action_probabilities[a] for a in actions]
        self.last_action = self.model.action_rng.choices(actions, weights=weights, k=1)[0]
        return self.last_action

    def step(self):
        """
        The main method called by the model scheduler in each simulation step (turn).
        Defines the sequence of actions an agent takes in one turn.
        """
        self.update_internal_state() # Update emotional levels and other internal states.
        self.adapt_propensities() # Adjust personality traits based on recent experience.
        self.make_offer() # Formulate and make a new offer.
        self.history_offers.append(self.current_offer) # Record own offer.
        # Record the other agent's offer for historical tracking.
        if self.last_received_message:
            self.history_other_offers.append(self.model.other_agent(self).current_offer)


# ============================================================
# 3.  hc Negotiator ------------------------------------
# ============================================================
class hcNegotiator(NegotiatorAgent):
    """
    Represents a hc negotiator, characterized by high-context communication,
    strong face sensitivity, and a preference for indirectness.
    """
    def __init__(self, unique_id, model, initial_offer, bargaining_role="claimant"):
        # Define the typical ranges for hc specific traits.
        directness_propensity_range = (0.1, 0.3)  # Tendency towards low directness.
        concession_propensity_range = (
            (0.3, 0.5)
            if model.component_enabled("concession_initialization")
            else COMM_ONLY_CONCESSION_RANGE
        )
        trust_initial_range = (
            (0.4, 0.6)
            if model.component_enabled("trust_initialization")
            else COMM_ONLY_TRUST_RANGE
        )

        # Call the parent class's constructor with these specific ranges.
        super().__init__(unique_id, model, initial_offer,
                         directness_propensity_range, concession_propensity_range, trust_initial_range,
                         context_type="HC", bargaining_role=bargaining_role)

        # Specific traits for hc negotiator, randomized within their cultural norm.
        self.face_sensitivity = model.init_rng.uniform(0.8, 1.0) # High importance of 'face'.
        # Legacy draw retained ONLY to preserve the pre-refactor initialization RNG sequence.
        # It is no longer used to decide whether a message is mismatched.
        self.tolerance_for_directness = model.init_rng.uniform(0.05, 0.15)
        self.indirect_communication_preference = model.init_rng.uniform(0.7, 0.9) # Strong preference for indirectness.

    def _process_message(self, message: Message):
        """
        Defines how a hc negotiator reacts to a received message.
        Highly sensitive to directness and implicit signals.
        """
        mismatch = self.communication_mismatch(message.directness_score)
        if mismatch > 0.0:
            if self.model.component_enabled("context_mismatch_response"):
                threat = mismatch * self.face_sensitivity
                if self.model.component_enabled("face_pathway"):
                    self.face_loss_level = min(
                        1.0, self.face_loss_level + threat * 0.2 * self.model.action_rng.random()
                    )
                self.frustration_level = min(
                    1.0, self.frustration_level + threat * 0.1 * self.model.action_rng.random()
                )
                self.trust_level = max(
                    0.0, self.trust_level - threat * 0.05 * self.model.action_rng.random()
                )
            else:
                if self.model.component_enabled("face_pathway"):
                    threat = mismatch * self.face_sensitivity
                    self.face_loss_level = min(
                        1.0, self.face_loss_level + threat * 0.2 * self.model.action_rng.random()
                    )
                self.frustration_level = min(
                    1.0, self.frustration_level
                    + mismatch * COMM_ONLY_MISMATCH_FRUSTRATION * self.model.action_rng.random(),
                )
                self.trust_level = max(
                    0.0, self.trust_level
                    - mismatch * COMM_ONLY_MISMATCH_TRUST * self.model.action_rng.random(),
                )

        # HC's non-face tone response is shared across the two anchors. Face-specific
        # apology repair belongs to the face component, not the signal component.
        if message.implicit_signal == "firm":
            self.frustration_level = min(
                1.0, self.frustration_level + 0.05 * self.model.action_rng.random()
            )
        elif message.implicit_signal == "conciliatory":
            self.trust_level = min(
                1.0, self.trust_level + 0.05 * self.model.action_rng.random()
            )
        elif message.implicit_signal == "apologetic":
            if self.model.component_enabled("face_pathway"):
                self.face_loss_level = max(
                    0.0, self.face_loss_level - 0.1 * self.model.action_rng.random()
                )
            self.trust_level = min(
                1.0, self.trust_level + 0.05 * self.model.action_rng.random()
            )

    def make_offer(self):
        """
        NOTE: Not called by NegotiationModel.step() in the current synchronous
        two-phase protocol, which uses plan_offer()/commit instead. Retained as
        a compatibility wrapper around the role-general planning logic.
        """
        plan = self.plan_offer(
            self.model.claimant_agent.current_offer,
            self.model.grantor_agent.current_offer,
        )
        if plan["action"] == "Withdraw":
            self.model.deadlock_occurred = True
            self.model.termination_reason = "stochastic_withdraw"
            self.model._set_termination_actors([self])
            self.model.running = False
            return

        self.previous_offer = self.current_offer
        self.current_offer = plan["next_offer"]
        self.model._sync_offer_attributes()
        self.model.other_agent(self).receive_message(plan["message"])

    def plan_offer(self, snapshot_claimant_offer: float, snapshot_grantor_offer: float):
        """Plan HC's action from a beginning-of-turn snapshot without changing shared state.

        Communication context determines message/psychological behavior; bargaining role
        determines the direction of concession and hardening.
        """
        gap = max(0.0, snapshot_claimant_offer - snapshot_grantor_offer)
        my_offer = snapshot_claimant_offer if self.bargaining_role == "claimant" else snapshot_grantor_offer
        action = self.select_action(face_relevant=self.model.component_enabled("face_pathway"))

        if action == "Withdraw":
            return {"action": action, "next_offer": my_offer, "message": None}

        if action == "Concede":
            amount = gap * self.concession_propensity * self.model.action_rng.uniform(
                self.model.action_params["concession_min"], self.model.action_params["concession_max"]
            )
            amount = min(gap, max(0.0, amount))
            if self.bargaining_role == "claimant":
                next_offer = max(0.0, my_offer - amount)
            else:
                next_offer = min(self.model.issue_value, my_offer + amount)
            signal = "conciliatory"
            content = f"With mutual understanding, my proposal is now around {next_offer:.2f}."
        elif action == "Harden":
            amount = self.model.issue_value * self.model.action_rng.uniform(
                self.model.action_params["harden_min"], self.model.action_params["harden_max"]
            ) * (
                0.5 + self.frustration_level
                + (self.face_loss_level if self.model.component_enabled("face_pathway") else 0.0)
            )
            if self.bargaining_role == "claimant":
                next_offer = min(self.model.issue_value, my_offer + amount)
            else:
                next_offer = max(0.0, my_offer - amount)
            signal = "firm"
            content = f"It is difficult to move further; my proposal is {next_offer:.2f}."
        else:  # Maintain
            next_offer = my_offer
            signal = (
                "firm"
                if self.model.component_enabled("face_pathway") and self.face_loss_level >= 0.5
                else "neutral"
            )
            content = f"For now, my proposal remains {next_offer:.2f}."

        final_directness = min(
            1.0,
            self.directness_propensity
            + self.model.hc_harden_directness_multiplier * self.frustration_level
            if action == "Harden" else self.directness_propensity,
        )
        return {
            "action": action,
            "next_offer": next_offer,
            "message": Message(self.unique_id, content, final_directness, signal),
        }

    def update_internal_state(self):
        """
        Overrides the base method to include specific updates for hc negotiator,
        especially regarding face loss.
        """
        super().update_internal_state() # Call the parent's update logic first.

        if not self.model.component_enabled("face_pathway"):
            # Face is not an active pathway in this component specification.
            self.face_loss_level = 0.0
            self.threshold_hit_reasons = (
                ["frustration_threshold"]
                if self.frustration_level >= self.deadlock_threshold else []
            )
            return

        # If the opposing party made a significant concession, it can reduce hc face loss.
        if self.model.concession_amount(self.model.other_agent(self)) > 0.05 * self.model.issue_value:
            self.face_loss_level = max(0.0, self.face_loss_level - 0.05 * self.model.action_rng.random()) # Reduce face loss randomly.
            self.trust_level = min(1.0, self.trust_level + 0.05 * self.model.action_rng.random()) # Build trust.

        # Check for deadlock conditions specific to hc negotiator (frustration OR face loss).
        # Both conditions can be true simultaneously, and LC's own threshold check runs
        # right after this one in the same turn -- so this method only RECORDS which of
        # HC's own thresholds are currently crossed. It does not set model-level
        # termination state directly, because doing so here let LC's subsequent check
        # silently overwrite HC's recorded reason on turns where both cross in the same
        # turn. NegotiationModel.step() aggregates both agents' threshold_hit_reasons
        # after both update_internal_state() calls have run, and decides termination once.
        frustration_hit = self.frustration_level >= self.deadlock_threshold
        face_hit = self.face_loss_level >= self.deadlock_threshold
        reasons = []
        if face_hit:
            reasons.append("face_threshold")
        if frustration_hit:
            reasons.append("frustration_threshold")
        self.threshold_hit_reasons = reasons


# ============================================================
# 4.  lc Negotiator -------------------------------------
# ============================================================
class lcNegotiator(NegotiatorAgent):
    """
    Represents a lc negotiator, typically low-context, task-oriented,
    and preferring direct communication.
    """
    def __init__(self, unique_id, model, initial_offer, bargaining_role="grantor"):
        # Define the typical ranges for lc specific traits.
        directness_propensity_range = (0.7, 0.9)  # Tendency towards high directness.
        concession_propensity_range = (
            (0.5, 0.7)
            if model.component_enabled("concession_initialization")
            else COMM_ONLY_CONCESSION_RANGE
        )
        trust_initial_range = (
            (0.5, 0.7)
            if model.component_enabled("trust_initialization")
            else COMM_ONLY_TRUST_RANGE
        )

        # Call the parent class's constructor with these specific ranges.
        super().__init__(unique_id, model, initial_offer,
                         directness_propensity_range, concession_propensity_range, trust_initial_range,
                         context_type="LC", bargaining_role=bargaining_role)

        # Specific traits for lc negotiator, randomized.
        # Legacy draw retained ONLY to preserve the pre-refactor initialization RNG sequence.
        # It is no longer used to decide whether a message is mismatched.
        self.tolerance_for_indirectness = model.init_rng.uniform(0.4, 0.6)
        self.task_orientation = model.init_rng.uniform(0.6, 0.8) # High focus on achieving negotiation goals.
        if model.profile_rng_layout == "communication_only":
            # HC consumes three context-specific initialization draws while LC consumes
            # two. Consume one inert LC padding draw only in the ablation so changing
            # context labels does not shift later agents' initialization RNG positions.
            model.init_rng.random()

    def _process_message(self, message: Message):
        """
        Defines how a lc negotiator reacts to a received message.
        Sensitive to indirectness and implicit signals.
        """
        mismatch = self.communication_mismatch(message.directness_score)
        if mismatch > 0.0:
            if self.model.component_enabled("context_mismatch_response"):
                magnitude = mismatch * self.task_orientation
                self.frustration_level = min(
                    1.0, self.frustration_level + magnitude * 0.2 * self.model.action_rng.random()
                )
                self.trust_level = max(
                    0.0, self.trust_level - magnitude * 0.05 * self.model.action_rng.random()
                )
            else:
                self.frustration_level = min(
                    1.0, self.frustration_level
                    + mismatch * COMM_ONLY_MISMATCH_FRUSTRATION * self.model.action_rng.random(),
                )
                self.trust_level = max(
                    0.0, self.trust_level
                    - mismatch * COMM_ONLY_MISMATCH_TRUST * self.model.action_rng.random(),
                )

        if message.implicit_signal == "firm":
            self.frustration_level = min(
                1.0, self.frustration_level + 0.05 * self.model.action_rng.random()
            )
            if self.model.component_enabled("context_signal_response"):
                self.concession_propensity = max(
                    0.1, self.concession_propensity - 0.05 * self.model.action_rng.random()
                )
        elif message.implicit_signal == "conciliatory":
            self.trust_level = min(
                1.0, self.trust_level + 0.05 * self.model.action_rng.random()
            )
            if self.model.component_enabled("context_signal_response"):
                self.concession_propensity = min(
                    1.0, self.concession_propensity + 0.05 * self.model.action_rng.random()
                )
        elif message.implicit_signal == "apologetic":
            if self.model.component_enabled("context_signal_response"):
                self.frustration_level = max(
                    0.0, self.frustration_level - 0.1 * self.model.action_rng.random()
                )
            self.trust_level = min(
                1.0, self.trust_level + 0.05 * self.model.action_rng.random()
            )

    def make_offer(self):
        """
        NOTE: Not called by NegotiationModel.step() in the current synchronous
        two-phase protocol, which uses plan_offer()/commit instead. Retained as
        a compatibility wrapper around the role-general planning logic.
        """
        plan = self.plan_offer(
            self.model.claimant_agent.current_offer,
            self.model.grantor_agent.current_offer,
        )
        if plan["action"] == "Withdraw":
            self.model.deadlock_occurred = True
            self.model.termination_reason = "stochastic_withdraw"
            self.model._set_termination_actors([self])
            self.model.running = False
            return

        self.previous_offer = self.current_offer
        self.current_offer = plan["next_offer"]
        self.model._sync_offer_attributes()
        self.model.other_agent(self).receive_message(plan["message"])

    def plan_offer(self, snapshot_claimant_offer: float, snapshot_grantor_offer: float):
        """Plan LC's action from a beginning-of-turn snapshot without changing shared state.

        Communication context determines message/psychological behavior; bargaining role
        determines the direction of concession and hardening.
        """
        gap = max(0.0, snapshot_claimant_offer - snapshot_grantor_offer)
        my_offer = snapshot_claimant_offer if self.bargaining_role == "claimant" else snapshot_grantor_offer
        action = self.select_action(face_relevant=False)

        if action == "Withdraw":
            return {"action": action, "next_offer": my_offer, "message": None}

        if action == "Concede":
            amount = gap * self.concession_propensity * self.model.action_rng.uniform(
                self.model.action_params["concession_min"], self.model.action_params["concession_max"]
            )
            amount = min(gap, max(0.0, amount))
            if self.bargaining_role == "claimant":
                next_offer = max(0.0, my_offer - amount)
            else:
                next_offer = min(self.model.issue_value, my_offer + amount)
            signal = "conciliatory"
            content = f"To move forward, I can offer {next_offer:.2f}."
        elif action == "Harden":
            amount = self.model.issue_value * self.model.action_rng.uniform(
                self.model.action_params["harden_min"], self.model.action_params["harden_max"]
            ) * (0.5 + self.frustration_level)
            if self.bargaining_role == "claimant":
                next_offer = min(self.model.issue_value, my_offer + amount)
            else:
                next_offer = max(0.0, my_offer - amount)
            signal = "firm"
            content = f"My position is firm; I can offer {next_offer:.2f}."
        else:  # Maintain
            next_offer = my_offer
            signal = "neutral"
            content = f"My offer remains {next_offer:.2f}."

        final_directness = min(
            1.0,
            self.directness_propensity
            + self.model.lc_harden_directness_multiplier * self.frustration_level
            if action == "Harden" else self.directness_propensity,
        )
        return {
            "action": action,
            "next_offer": next_offer,
            "message": Message(self.unique_id, content, final_directness, signal),
        }

    def update_internal_state(self):
        """
        Overrides the base method to include specific deadlock check for lc negotiator.
        """
        super().update_internal_state() # Call the parent's update logic first.
        # Check for deadlock conditions specific to lc negotiator (frustration only).
        # See hcNegotiator.update_internal_state() for why this only records the flag
        # rather than setting model-level termination state directly.
        self.threshold_hit_reasons = ["frustration_threshold"] if self.frustration_level >= self.deadlock_threshold else []


# ============================================================
# 5.  Mediator Agent -----------------------------------------
# ============================================================
class MediatorAgent(mesa.Agent):
    """
    An agent that facilitates communication and helps reduce friction between negotiators.
    It intervenes by subtly influencing their internal states and propensities.
    """
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        # Base strength of the mediator's influence.
        self.intervention_strength = 0.1

        # DataCollector compatibility:
        # Mesa evaluates agent reporters for every registered agent, including
        # the mediator. These are reporting placeholders only; they do not change
        # the mediator's intervention logic or negotiator behavior.
        self.frustration_level = np.nan
        self.face_loss_level = np.nan
        self.trust_level = np.nan
        self.directness_propensity = np.nan
        self.concession_propensity = np.nan
        self.last_action = "Mediator"
        self.action_probabilities = {
            "Concede": np.nan,
            "Maintain": np.nan,
            "Harden": np.nan,
            "Withdraw": np.nan,
        }

    def step(self):
        """
        The mediator's actions in each simulation step.
        It observes the agents and intervenes strategically.
        """
        agents = [self.model.claimant_agent, self.model.grantor_agent]
        # Dedicated RNG stream: the mediator must NOT draw from the same stream as the
        # negotiators. Otherwise mediator activation would shift negotiator draws.
        rng = self.model.mediator_rng

        # --- Intervention Strategy ---
        # Intervention 1: Reduce high negative emotions (frustration, face loss) in both agents.
        # Claimant then grantor preserves the original RNG order in the default HC/LC dyad.
        for agent in agents:
            if agent.frustration_level > 0.5:
                agent.frustration_level = max(
                    0.0,
                    agent.frustration_level - self.intervention_strength * rng.uniform(0.5, 1.5),
                )
        for agent in agents:
            if (
                self.model.component_enabled("face_pathway")
                and agent.context_type == "HC"
                and agent.face_loss_level > 0.5
            ):
                agent.face_loss_level = max(
                    0.0,
                    agent.face_loss_level - self.intervention_strength * 0.5 * rng.uniform(0.5, 1.5),
                )

        # Intervention 2: Nudge directness propensities closer.
        directness_diff = abs(agents[0].directness_propensity - agents[1].directness_propensity)
        if directness_diff > 0.4: # Arbitrary threshold for "significant difference"
            less_direct, more_direct = sorted(agents, key=lambda a: a.directness_propensity)
            less_direct.directness_propensity = min(
                1.0,
                less_direct.directness_propensity + self.intervention_strength * 0.1 * rng.random(),
            )
            more_direct.directness_propensity = max(
                0.0,
                more_direct.directness_propensity - self.intervention_strength * 0.1 * rng.random(),
            )

        # Intervention 3: Encourage concessions if negotiation is stalled.
        if any(agent.consecutive_no_progress_turns > 5 for agent in agents):
            target = self.model.claimant_agent if rng.random() < 0.5 else self.model.grantor_agent
            target.concession_propensity = min(
                1.0,
                target.concession_propensity + self.intervention_strength * 0.1 * rng.random(),
            )

        # Intervention 4: Build trust if it's low.
        for agent in agents:
            if agent.trust_level < 0.3 and rng.random() < 0.2:
                agent.trust_level = min(
                    1.0,
                    agent.trust_level + self.intervention_strength * 0.1 * rng.random(),
                )

class NegotiationModel(mesa.Model):
    """
    The main model class for the negotiation simulation. It orchestrates the agents,
    manages the simulation steps, and collects data.
    """
    def __init__(self, *, num_turns: int = 100, issue_value: float = 100.0, mediator: bool = False,
                 seed: int | None = None, claimant_context: str = "HC", grantor_context: str = "LC",
                 communication_tolerance: float = 0.20, profile_mode: str = "full",
                 hc_harden_directness_multiplier: float = 0.20,
                 lc_harden_directness_multiplier: float = 0.15):
        # Initialize the Mesa Model, optionally with a random seed for reproducibility.
        super().__init__(seed=seed)

        claimant_context = claimant_context.upper()
        grantor_context = grantor_context.upper()
        if claimant_context not in VALID_CONTEXTS:
            raise ValueError(f"claimant_context must be one of {sorted(VALID_CONTEXTS)}")
        if grantor_context not in VALID_CONTEXTS:
            raise ValueError(f"grantor_context must be one of {sorted(VALID_CONTEXTS)}")
        profile_mode = profile_mode.lower()
        if profile_mode not in VALID_PROFILE_MODES:
            raise ValueError(f"profile_mode must be one of {sorted(VALID_PROFILE_MODES)}")
        self.profile_mode = profile_mode
        self.profile_spec = dict(PROFILE_SPECS[profile_mode])
        self.profile_rng_layout = self.profile_spec["rng_layout"]
        self.hc_harden_directness_multiplier = float(hc_harden_directness_multiplier)
        self.lc_harden_directness_multiplier = float(lc_harden_directness_multiplier)
        if self.hc_harden_directness_multiplier < 0.0 or self.lc_harden_directness_multiplier < 0.0:
            raise ValueError("hardening directness multipliers must be non-negative")
        communication_tolerance = float(communication_tolerance)
        if not 0.0 <= communication_tolerance <= 1.0:
            raise ValueError("communication_tolerance must be between 0.0 and 1.0")
        # Shared width of the receiver's accepted directness band. The default 0.20
        # equals the full support width of each baseline within-context directness
        # distribution (HC 0.10-0.30; LC 0.70-0.90), guaranteeing that baseline
        # within-context messages are compatible without tuning to outcome rates.
        self.communication_tolerance = communication_tolerance

        # --- Dedicated RNG streams -----------------------------------------
        # Previously this model (and its agents) drew almost all randomness from
        # Python's global `random` module rather than a seeded generator owned by
        # the model, so NegotiationModel(seed=...) did not actually control
        # reproducibility on its own. It now owns three independent
        # random.Random streams:
        #   - init_rng:     initial trait/offer sampling (drawn once, at construction)
        #   - action_rng:   all negotiator action selection, magnitudes, and
        #                   message-driven psychological-state updates, every turn
        #   - mediator_rng: the mediator's own interventions
        # Keeping these separate means (a) the same `seed` reproduces a run exactly,
        # and (b) turning the mediator on/off no longer perturbs the negotiators'
        # draw sequence at the moment of divergence. This is more limited than a full
        # paired counterfactual, though: mediation changes agent state (frustration,
        # face loss, trust, propensities), and several branches in
        # update_internal_state()/adapt_propensities() only execute -- and only
        # consume action_rng draws -- conditional on that state. So mediator-on and
        # mediator-off runs sharing a seed start from identical initial conditions and
        # independently-seeded mediator randomness, but their action_rng draw
        # sequences can still diverge endogenously from turn 1 onward as the
        # treatment changes the trajectory. That's expected for ordinary Monte Carlo
        # inference, not a bug -- exact event-by-event common random numbers would
        # require keyed shocks per agent x turn x process, which is not attempted
        # here -- but this should not be described as a fully paired design.
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        self.model_seed = seed
        self.init_rng = random.Random(_substream_seed(seed, "init"))
        self.action_rng = random.Random(_substream_seed(seed, "action"))
        self.mediator_rng = random.Random(_substream_seed(seed, "mediator"))

        # Maximum number of turns the negotiation can last.
        self.num_turns = num_turns
        # The total value or pie that needs to be divided between the negotiators.
        self.issue_value = issue_value
        # Tracks the current turn number in the simulation.
        self.current_turn = 0
        # Boolean flag to control if the simulation is still running.
        self.running = True
        # Flag indicating if a deadlock has occurred.
        self.deadlock_occurred = False
        # Flag indicating if an agreement has been reached.
        self.agreement_reached = False
        # Final agreed allocation to the HC negotiator; set only when agreement is reached.
        self.settlement_value = None
        # Why/who ended the negotiation. `termination_reason` is one of
        # "agreement", "turn0_agreement", role-prefixed psychological-threshold
        # reasons such as "claimant_face_threshold" / "grantor_frustration_threshold"
        # (or "+"-joined when multiple thresholds fire together),
        # "stochastic_withdraw", "max_turns", or None while still running.
        #
        # Role and communication context are recorded separately. The legacy
        # `termination_actor` field is retained as a backward-compatible alias for
        # `termination_actor_role`. `termination_actor_context` is "HC", "LC", or
        # "HC+LC" when terminating actors span both contexts. When both negotiators
        # in a same-context dyad terminate together, role="both" and context remains
        # that shared context (e.g. role="both", context="HC").
        self.termination_reason = None
        self.termination_actor = None
        self.termination_actor_role = None
        self.termination_actor_context = None
        # Agreement tolerance as a fraction of issue value; GUI may override it.
        self.gap_tolerance = 0.03
        # Configurable stochastic action-model coefficients and magnitude ranges.
        self.action_params = DEFAULT_ACTION_PARAMS.copy()

        # Communication context is assigned independently of bargaining role.
        self.claimant_context = claimant_context
        self.grantor_context = grantor_context

        # --- Initial Offers ---
        # Both offers refer to the SAME quantity. Bargaining role, not communication
        # context, determines which side starts high (claimant) or low (grantor).
        self.claimant_offer = 0.6 * issue_value + self.init_rng.uniform(-0.05, 0.05) * issue_value
        self.grantor_offer = 0.4 * issue_value + self.init_rng.uniform(-0.05, 0.05) * issue_value

        # --- Agent Setup ---
        self.claimant_agent = self._create_negotiator(
            claimant_context, "claimant", self.claimant_offer
        )
        self.grantor_agent = self._create_negotiator(
            grantor_context, "grantor", self.grantor_offer
        )
        self.negotiators = [self.claimant_agent, self.grantor_agent]

        # Legacy HC/LC aliases remain available only when each context is unique.
        hc_agents = [a for a in self.negotiators if a.context_type == "HC"]
        lc_agents = [a for a in self.negotiators if a.context_type == "LC"]
        self.hc_agent = hc_agents[0] if len(hc_agents) == 1 else None
        self.lc_agent = lc_agents[0] if len(lc_agents) == 1 else None
        self._sync_offer_attributes()
        # Negotiators are NOT placed in RandomActivation. The model uses an explicit
        # two-phase protocol so both agents decide from the same beginning-of-turn offers/state.

        # --- Mediator Setup ---
        # The mediator, when enabled, is called deterministically by model.step().
        self.mediator_active = mediator
        if mediator:
            self.mediator_agent = MediatorAgent(self.next_id(), self)

        # --- Objective bargaining-progress tracking ---
        # A turn counts as progress only if the unresolved gap shrinks by at least
        # progress_epsilon * issue_value. GUI may override the default 0.5%.
        self.progress_epsilon = 0.005
        self.previous_gap = self.current_gap()
        self.last_gap_reduction = 0.0

        # --- Explicit agent-state history ---
        # We do not rely on Mesa scheduler Step for agent time-series because
        # negotiators are updated synchronously without scheduler activation.
        self.agent_history = []

        # --- Data Collection Setup ---
        # DataCollector collects specified data from the model and agents each turn.
        self.datacollector = mesa.DataCollector(
            model_reporters={
                # Role-based reporters used by context/role experiments.
                "ClaimantOffer": lambda m: m.claimant_agent.current_offer,
                "GrantorOffer": lambda m: m.grantor_agent.current_offer,
                "ClaimantContext": "claimant_context",
                "GrantorContext": "grantor_context",
                "ProfileMode": "profile_mode",
                "FacePathwayActive": lambda m: m.component_enabled("face_pathway"),
                "ContextMismatchResponseActive": lambda m: m.component_enabled("context_mismatch_response"),
                "ContextSignalResponseActive": lambda m: m.component_enabled("context_signal_response"),
                "DeadlockStatus": "deadlock_occurred",
                "AgreementStatus": "agreement_reached",
                "OfferGap": lambda m: m.current_gap(),
                "GapReduction": "last_gap_reduction",
                "NoProgressTurns": lambda m: m.claimant_agent.consecutive_no_progress_turns,
                "Settlement": lambda m: m.settlement_value if m.settlement_value is not None else np.nan,
                "TerminationReason": lambda m: m.termination_reason if m.termination_reason is not None else "",
                # Legacy field retained for existing downstream code; it is role-based.
                "TerminationActor": lambda m: m.termination_actor if m.termination_actor is not None else "",
                "TerminationActorRole": lambda m: m.termination_actor_role if m.termination_actor_role is not None else "",
                "TerminationActorContext": lambda m: m.termination_actor_context if m.termination_actor_context is not None else "",
                "Claimant_Frustration": lambda m: m.claimant_agent.frustration_level,
                "Grantor_Frustration": lambda m: m.grantor_agent.frustration_level,
                "Claimant_Trust": lambda m: m.claimant_agent.trust_level,
                "Grantor_Trust": lambda m: m.grantor_agent.trust_level,
                "Claimant_DirectnessPropensity": lambda m: m.claimant_agent.directness_propensity,
                "Grantor_DirectnessPropensity": lambda m: m.grantor_agent.directness_propensity,
                "Claimant_PreferredDirectness": lambda m: m.claimant_agent.preferred_directness,
                "Grantor_PreferredDirectness": lambda m: m.grantor_agent.preferred_directness,
                "CommunicationTolerance": "communication_tolerance",
                "Claimant_ConcessionPropensity": lambda m: m.claimant_agent.concession_propensity,
                "Grantor_ConcessionPropensity": lambda m: m.grantor_agent.concession_propensity,
                "Claimant_FaceLoss": lambda m: m.claimant_agent.face_loss_level,
                "Grantor_FaceLoss": lambda m: m.grantor_agent.face_loss_level,
                # Legacy default-dyad reporters retained for the existing GUI/scripts.
                "hcOffer": lambda m: m.hc_agent.current_offer if m.hc_agent is not None else np.nan,
                "lcOffer": lambda m: m.lc_agent.current_offer if m.lc_agent is not None else np.nan,
                "HC_Frustration": lambda m: m.hc_agent.frustration_level if m.hc_agent is not None else np.nan,
                "LC_Frustration": lambda m: m.lc_agent.frustration_level if m.lc_agent is not None else np.nan,
                "HC_Trust": lambda m: m.hc_agent.trust_level if m.hc_agent is not None else np.nan,
                "LC_Trust": lambda m: m.lc_agent.trust_level if m.lc_agent is not None else np.nan,
                "HC_DirectnessPropensity": lambda m: m.hc_agent.directness_propensity if m.hc_agent is not None else np.nan,
                "LC_DirectnessPropensity": lambda m: m.lc_agent.directness_propensity if m.lc_agent is not None else np.nan,
                "HC_ConcessionPropensity": lambda m: m.hc_agent.concession_propensity if m.hc_agent is not None else np.nan,
                "LC_ConcessionPropensity": lambda m: m.lc_agent.concession_propensity if m.lc_agent is not None else np.nan,
                "HC_FaceLoss": lambda m: m.hc_agent.face_loss_level if m.hc_agent is not None else np.nan,
            },
            agent_reporters={
                "Turn": lambda a: a.model.current_turn,
                "ContextType": lambda a: getattr(a, "context_type", "Mediator"),
                "BargainingRole": lambda a: getattr(a, "bargaining_role", "mediator"),
                "Frustration": "frustration_level",
                "FaceLoss": "face_loss_level",
                "Trust": "trust_level",
                "DirectnessPropensity": "directness_propensity",
                "ConcessionPropensity": "concession_propensity",
                "Action": "last_action",
                "P_Concede": lambda a: a.action_probabilities.get("Concede", np.nan),
                "P_Maintain": lambda a: a.action_probabilities.get("Maintain", np.nan),
                "P_Harden": lambda a: a.action_probabilities.get("Harden", np.nan),
                "P_Withdraw": lambda a: a.action_probabilities.get("Withdraw", np.nan),
            },
        )

        # NOTE: the initial-agreement check is deliberately NOT run automatically here.
        # See finalize_initial_state() below -- callers that override any parameters
        # after construction (e.g. the GUI's apply_parameters()) must call it explicitly
        # AFTER those overrides, or the check would test randomly-drawn constructor
        # values that are about to be discarded, and produce a spurious extra
        # data-collection row ahead of the caller's own genuine initial-state capture.

    def component_enabled(self, component_name: str) -> bool:
        """Return whether one frozen full-profile component is active."""
        if component_name not in COMPONENT_NAMES:
            raise ValueError(f"unknown component: {component_name}")
        return bool(self.profile_spec[component_name])

    def _create_negotiator(self, context_type: str, role: str, initial_offer: float):
        if context_type == "HC":
            return hcNegotiator(self.next_id(), self, initial_offer, bargaining_role=role)
        return lcNegotiator(self.next_id(), self, initial_offer, bargaining_role=role)

    def other_agent(self, agent: NegotiatorAgent) -> NegotiatorAgent:
        if agent is self.claimant_agent:
            return self.grantor_agent
        if agent is self.grantor_agent:
            return self.claimant_agent
        raise ValueError("Agent is not one of this model's negotiators")

    def _set_termination_actors(self, agents):
        """Record terminating negotiator(s) by bargaining role and communication context.

        This is instrumentation only: it does not change termination logic. The legacy
        `termination_actor` attribute remains a role-based alias for compatibility.
        """
        actors = list(dict.fromkeys(agents))
        if not actors:
            self.termination_actor = None
            self.termination_actor_role = None
            self.termination_actor_context = None
            return

        roles = {agent.bargaining_role for agent in actors}
        contexts = {agent.context_type for agent in actors}
        role_value = "both" if len(roles) > 1 else next(iter(roles))
        context_value = "+".join(sorted(contexts))

        self.termination_actor_role = role_value
        self.termination_actor_context = context_value
        self.termination_actor = role_value

    def current_gap(self) -> float:
        return max(0.0, self.claimant_agent.current_offer - self.grantor_agent.current_offer)

    @staticmethod
    def concession_amount(agent: NegotiatorAgent) -> float:
        """Amount the agent moved toward agreement since its previous offer."""
        if agent.bargaining_role == "claimant":
            return max(0.0, agent.previous_offer - agent.current_offer)
        return max(0.0, agent.current_offer - agent.previous_offer)

    def _sync_offer_attributes(self):
        self.claimant_offer = self.claimant_agent.current_offer
        self.grantor_offer = self.grantor_agent.current_offer
        self.hc_offer = self.hc_agent.current_offer if self.hc_agent is not None else np.nan
        self.lc_offer = self.lc_agent.current_offer if self.lc_agent is not None else np.nan

    def _aggregate_threshold_termination(self):
        events = []
        for agent in self.negotiators:
            for reason in agent.threshold_hit_reasons:
                events.append(f"{agent.bargaining_role}_{reason}")
        if not events:
            return False

        self.deadlock_occurred = True
        self.termination_reason = "+".join(events)
        terminating_agents = [agent for agent in self.negotiators if agent.threshold_hit_reasons]
        self._set_termination_actors(terminating_agents)
        return True

    def finalize_initial_state(self):
        """
        Must be called once, after construction AND after any post-construction
        parameter overrides (initial offers, gap_tolerance, agent traits, etc.) have
        been applied -- and before the first model.step().
        """
        if self.check_agreement():
            self.agreement_reached = True
            self.termination_reason = "turn0_agreement"
            self.settlement_value = (
                self.claimant_agent.current_offer + self.grantor_agent.current_offer
            ) / 2.0
            self.running = False
            print(f"Agreement already present at initialization; settlement = {self.settlement_value:.2f}")

    def record_agent_states(self):
        """Record negotiator states using the explicit negotiation turn counter."""
        for agent in self.negotiators:
            self.agent_history.append({
                "Turn": self.current_turn,
                "AgentID": agent.unique_id,
                "AgentType": agent.context_type.lower(),
                "ContextType": agent.context_type,
                "BargainingRole": agent.bargaining_role,
                "Frustration": agent.frustration_level,
                "FaceLoss": agent.face_loss_level,
                "Trust": agent.trust_level,
                "DirectnessPropensity": agent.directness_propensity,
                "ConcessionPropensity": agent.concession_propensity,
                "Action": agent.last_action,
                "P_Concede": agent.action_probabilities.get("Concede", np.nan),
                "P_Maintain": agent.action_probabilities.get("Maintain", np.nan),
                "P_Harden": agent.action_probabilities.get("Harden", np.nan),
                "P_Withdraw": agent.action_probabilities.get("Withdraw", np.nan),
            })

    def _update_objective_progress(self, start_gap: float, end_gap: float):
        """Update the shared stall counter from actual reduction in the bargaining gap."""
        self.previous_gap = start_gap
        self.last_gap_reduction = start_gap - end_gap
        epsilon_abs = self.progress_epsilon * self.issue_value

        if self.last_gap_reduction < epsilon_abs:
            new_count = self.claimant_agent.consecutive_no_progress_turns + 1
        else:
            new_count = 0

        # Bargaining progress is a property of the negotiation, so both agents see the same stall count.
        self.claimant_agent.consecutive_no_progress_turns = new_count
        self.grantor_agent.consecutive_no_progress_turns = new_count

    def step(self):
        """
        Advance one negotiation turn using a synchronous two-phase protocol.

        Phase 1: both negotiators update their own internal states and independently
        plan an action from the SAME beginning-of-turn offer snapshot.
        Phase 2: both planned offer changes are committed together, messages are
        delivered, and objective gap progress is measured.
        """
        snapshot_claimant = self.claimant_agent.current_offer
        snapshot_grantor = self.grantor_agent.current_offer
        start_gap = max(0.0, snapshot_claimant - snapshot_grantor)

        # Optional mediator intervention has a fixed place in the turn, eliminating
        # the previous random scheduler-order effect.
        if self.mediator_active:
            self.mediator_agent.step()

        # Both agents update from information available before this turn's decisions.
        self.claimant_agent.update_internal_state()
        self.grantor_agent.update_internal_state()

        # Aggregate psychological-threshold termination once, after both updates.
        if self._aggregate_threshold_termination():
            print(
                f"Turn {self.current_turn}: psychological deadlock threshold reached "
                f"-> {self.termination_reason}"
            )
        else:
            self.claimant_agent.adapt_propensities()
            self.grantor_agent.adapt_propensities()

        if self.deadlock_occurred:
            self.current_turn += 1
            self.running = False
            print(f"Deadlock occurred at turn {self.current_turn}")
            self.datacollector.collect(self)
            self.record_agent_states()
            return

        # Both planning calls use the same beginning-of-turn bargaining state.
        claimant_plan = self.claimant_agent.plan_offer(snapshot_claimant, snapshot_grantor)
        grantor_plan = self.grantor_agent.plan_offer(snapshot_claimant, snapshot_grantor)

        # Withdrawal is a simultaneous strategic decision and ends the negotiation.
        if claimant_plan["action"] == "Withdraw" or grantor_plan["action"] == "Withdraw":
            self.deadlock_occurred = True
            self.running = False
            self.current_turn += 1
            who = []
            withdrawing_agents = []
            if claimant_plan["action"] == "Withdraw":
                who.append("claimant")
                withdrawing_agents.append(self.claimant_agent)
            if grantor_plan["action"] == "Withdraw":
                who.append("grantor")
                withdrawing_agents.append(self.grantor_agent)
            self.termination_reason = "stochastic_withdraw"
            self._set_termination_actors(withdrawing_agents)
            print(f"Turn {self.current_turn}: {' and '.join(who)} withdrew; deadlock.")
            self.datacollector.collect(self)
            self.record_agent_states()
            return

        # Phase 2: commit both offer updates simultaneously.
        self.claimant_agent.previous_offer = snapshot_claimant
        self.grantor_agent.previous_offer = snapshot_grantor
        self.claimant_agent.current_offer = claimant_plan["next_offer"]
        self.grantor_agent.current_offer = grantor_plan["next_offer"]
        self._sync_offer_attributes()

        end_gap = self.current_gap()
        self._update_objective_progress(start_gap, end_gap)

        # Deliver both messages only after both decisions/offers have been committed.
        self.grantor_agent.receive_message(claimant_plan["message"])
        self.claimant_agent.receive_message(grantor_plan["message"])

        # Record completed-turn histories.
        self.claimant_agent.history_offers.append(self.claimant_agent.current_offer)
        self.grantor_agent.history_offers.append(self.grantor_agent.current_offer)
        self.claimant_agent.history_other_offers.append(self.grantor_agent.current_offer)
        self.grantor_agent.history_other_offers.append(self.claimant_agent.current_offer)

        self.current_turn += 1
        print(
            f"Turn {self.current_turn}: {self.claimant_context}-claimant action={claimant_plan['action']}, "
            f"offer={self.claimant_offer:.2f}; {self.grantor_context}-grantor action={grantor_plan['action']}, "
            f"offer={self.grantor_offer:.2f}; gap reduction={self.last_gap_reduction:.3f}; "
            f"no-progress turns={self.claimant_agent.consecutive_no_progress_turns}"
        )

        # --- Check End Conditions ---
        if self.check_agreement():
            self.agreement_reached = True
            self.termination_reason = "agreement"
            self.settlement_value = (
                self.claimant_agent.current_offer + self.grantor_agent.current_offer
            ) / 2.0
            self.running = False
            print(f"Agreement reached at turn {self.current_turn}; settlement = {self.settlement_value:.2f}")
        elif self.current_turn >= self.num_turns:
            self.running = False
            self.termination_reason = "max_turns"
            print("Max turns reached – no agreement")

        # Collect after outcome checks so final status is included.
        self.datacollector.collect(self)
        self.record_agent_states()

    def check_agreement(self) -> bool:
        """
        Determine whether the claimant and grantor proposals have converged.

        Agreement depends on bargaining role, not communication context.
        """
        closeness_tolerance = self.gap_tolerance * self.issue_value
        return self.current_gap() <= closeness_tolerance
