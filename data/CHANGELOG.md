# Dataset Changelog

## V1 (data/v1.csv) - regular shopping
- 300 records, is_festival = 0
- Return rate: 28.0%
- Mean discount: 15.7%, mean quantity: 1.80

## V2 (data/v2.csv) = V1 + festival shopping
- Added 120 festival records (data/festival.csv), is_festival = 1 -> total 420 records
- Changed order mix: more Electronics / Fashion / Home
- Changed discount pattern: mean discount 38.1% (V1: 15.7%)
- Larger baskets: mean quantity 2.42 (V1: 1.80)
- Festival return rate: 60.8% (V1: 28.0%)
- New relationship: very deep discounts (>35%) and bigger baskets raise return probability (impulse buying)

## Held-out set (data/holdout.csv)
- 100 records (60 regular + 40 festival), generated before V1/V2
- Common evaluation set for both models; excluded from all model fitting, tuning and selection
- Return rate: 37.0%

## Notes
- Missing values injected deliberately in product_rating, customer_past_return_rate, payment_method
- Seed = 42
