"""
Cleaning rules for the ATM data.

Every rule here comes from a problem we FOUND in train.csv with data_audit.py
(see reports/findings.yaml):

1. unit_mixup        - "Market" rows have distance_to_market_km in METRES, not km
2. target_typos      - 9 withdrawals were typed with an extra zero (10x too big)
3. spelling_variants - atm_type is written many ways ("MALL", " mall", "mal.")

The same functions are also used by the API (app/main.py), so the API cleans
its input exactly like the training data was cleaned.
"""

# Real withdrawals in train.csv are at most ~1030 thousand Rs.
# The typed-wrong ones start at 2415 (= 241.5 x 10). Nothing real lies in
# between, so any value above 2000 is treated as a 10x typo.
TARGET_TYPO_THRESHOLD = 2000

# Market offices wrote distance in metres: wrong value = right value x 1000
DISTANCE_UNIT_FACTOR = 1000

# The only category values the model knows (from the clean later.csv).
VALID_ATM_TYPES = {"standalone", "mall", "bank_branch"}
VALID_AREAS = {"Market", "Residential", "Highway"}


def normalize_atm_type(value):
    # "  MALL " -> "mall", then fix the short forms
    value = str(value).strip().lower()

    mapping = {
        "sta.": "standalone",
        "mal.": "mall",
        "ban.": "bank_branch",
        "bank branch": "bank_branch",
    }

    return mapping.get(value, value)


def normalize_area(value):
    # " market " / "MARKET" -> "Market" (the data uses Title Case)
    return str(value).strip().title()


def clean_train(df):
    df = df.copy()

    # 1. Unit mix-up: convert Market distances from metres back to km
    market_mask = df["area"] == "Market"
    df.loc[market_mask, "distance_to_market_km"] = (
        df.loc[market_mask, "distance_to_market_km"] / DISTANCE_UNIT_FACTOR
    )

    # 2. Target typos: divide the 10x-too-big withdrawals by 10
    typo_mask = df["withdrawal_thousand_rs"] > TARGET_TYPO_THRESHOLD
    df.loc[typo_mask, "withdrawal_thousand_rs"] = (
        df.loc[typo_mask, "withdrawal_thousand_rs"] / 10
    )

    # 3. Spelling variants: one spelling per ATM type
    df["atm_type"] = df["atm_type"].apply(normalize_atm_type)

    return df


def clean_later(df):
    # later.csv is already clean; we only standardise the labels to be safe
    df = df.copy()
    df["atm_type"] = df["atm_type"].apply(normalize_atm_type)
    return df
