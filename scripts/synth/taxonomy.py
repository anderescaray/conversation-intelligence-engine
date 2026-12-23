"""Banking77 intent names and the operational descriptions sent to generator and judge.

The texts live in `convintel.operators.intent.descriptions`, which the LLM intent verifier also
reads: the golden set is labeled against these strings and will evaluate that verifier, so a
second copy here could drift. This module only records how the synthetic data uses each version.

Version 1 served generators up to 3.2 and judge prompt v2. Version 2 (generator 3.3, judge prompt
v3) follows an audit against Banking77 train examples. Version 3 (generator 3.5, judge prompt v5)
separates a pair: the judge read two extra_charge_on_statement candidates as
card_payment_not_recognised because "unexplained" and "not recognised" overlap, while the train
examples separate them cleanly.
"""

from convintel.operators.intent.descriptions import (
    DESCRIPTIONS_VERSIONS,
    DescriptionsVersion,
    intent_descriptions,
)

TaxonomyVersion = DescriptionsVersion

DESCRIPTIONS = {version: intent_descriptions(version) for version in DESCRIPTIONS_VERSIONS}
INTENT_DESCRIPTIONS_V1 = DESCRIPTIONS[1]
INTENT_DESCRIPTIONS_V2 = DESCRIPTIONS[2]
INTENT_DESCRIPTIONS_V3 = DESCRIPTIONS[3]
INTENT_DESCRIPTIONS = INTENT_DESCRIPTIONS_V3
INTENTS = tuple(INTENT_DESCRIPTIONS_V1)

# Intents that version 2 reworded to tell them apart from a neighbour; labeling-guide-v1 repeats
# those descriptions verbatim.
CONFUSABLE_FAMILIES = (
    "card_payment_fee_charged",
    "change_pin",
    "getting_spare_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pin_blocked",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "topping_up_by_card",
)
