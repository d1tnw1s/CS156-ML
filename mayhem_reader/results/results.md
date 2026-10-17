# Results

Reviewed crops with a label: 1270. Crops marked as not in the reference set: 0 (none).

## Accuracy

| condition | icon type | n | accuracy | 95% interval | top 5 | hand check for 99% |
|---|---|---|---|---|---|---|
| naive | champion | 100 | 96.0% | 90.2% to 98.4% | 100.0% | 4.0% |
| naive | spell | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.0% |
| naive | augment | 391 | 9.5% | 6.9% to 12.8% | 11.5% | 99.2% |
| naive | item | 579 | 100.0% | 99.3% to 100.0% | 100.0% | 0.0% |
| naive | all | 1270 | 71.8% | 69.3% to 74.2% | 72.8% | 37.7% |
| rendered | champion | 100 | 100.0% | 96.3% to 100.0% | 100.0% | 0.0% |
| rendered | spell | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.0% |
| rendered | augment | 391 | 100.0% | 99.0% to 100.0% | 100.0% | 0.0% |
| rendered | item | 579 | 100.0% | 99.3% to 100.0% | 100.0% | 0.0% |
| rendered | all | 1270 | 100.0% | 99.7% to 100.0% | 100.0% | 0.0% |

## Drawing size chosen without labels

| icon type | size | mean best correlation |
|---|---|---|
| champion | 72 px | 0.9914 |
| spell | 26 px | 0.9864 |
| augment | 48 px | 0.9976 |
| item | 46 px | 0.9875 |

## Augment pictures

554 official augment icons collapse into 207 distinct pictures. 107 pictures belong to one augment, the busiest to 21.
Per crop, augment names still possible: 4.93 from the picture, 3.75 after the Mayhem pool, 1.91 after the rarity cue. Narrowed to exactly one augment: 63.2% of 391 crops. Left with no name, because no augment on the list has that picture in that color: 0.3%.

## Augment names (crops you named by hand)

| method | right name | share |
|---|---|---|
| picture only, first augment with that picture | 16 of 39 | 41.0% |
| plus Mayhem pool | 32 of 39 | 82.1% |
| plus rarity from tint | 39 of 39 | 100.0% |
| true name among the names still possible | 39 of 39 | 100.0% |

With the rarity cue, condition 3 gave no name for 0 of 39 (counted as wrong). On average 1.51 names were still possible, and 13 crops had more than one, where the single pick is a guess between identical icons.

Warning. Every typed name equals condition 3's own pick, including 13 crops with several possible names. If true_name was copied from my_guess, this table measures the model against itself. Hover those augments in the client instead.
