# Engine Failure Predictor

Predicts how many cycles (flights) a turbofan engine has left before it fails, using its sensor readings, so maintenance can be planned before a breakdown.

![Dashboard](dashboard.png)

## Results

Scored on 100 test engines that were not used for training.

| Model | RMSE (cycles) | MAE (cycles) |
|---|---|---|
| Always guess the average | 43.1 | 35.9 |
| Linear regression | 17.5 | 14.2 |
| **Random forest** | **14.7** | **11.2** |

25 of the test engines had 30 or fewer cycles left. The model caught 19 of them, with 1 false alarm.

![Predicted vs true](results.png)

## The change that helped most

The first version used raw sensor readings and missed 9 of the 25 engines close to failure. Engine 41 was one of the worst: the model predicted 66 cycles left, and the true number was 18.

That engine started with an unusually low `sensor_11` level. Its readings had climbed a lot, but they still looked normal next to other engines.

So I added a feature for each sensor: the engine's average over its last 10 cycles, minus the average of its own history so far. This tells the model how far an engine has moved from its own normal.

| Random forest | Before | After |
|---|---|---|
| RMSE | 18.4 | 14.7 |
| Failing engines caught | 16 of 25 | 19 of 25 |
| Prediction for engine 41 (true: 18) | 66 | 30 |

I tested windows of 5, 10 and 20 cycles with cross-validation. The scores were 12.5, 12.4 and 12.7, so the model is not sensitive to this choice.

## How it works

1. Remaining life is capped at 125 cycles in training, because healthy engines look alike.
2. Sensors that never change are dropped.
3. The change from each engine's own normal is added for every sensor, using past cycles only.
4. Models are compared with 5-fold cross-validation split by engine, so no engine is in both training and validation.

## Limitations

- The data is simulated, not recorded from real aircraft.
- It covers one operating condition and one type of fault.
- The model still misses 6 of the 25 engines close to failure at a 30-cycle limit. It predicts 30 to 41 cycles for them, so a slightly higher limit would catch most of them, at the cost of more false alarms.

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python download_data.py
python train.py            # compare models with cross-validation
python train.py --final    # train the final model and score it on the test engines
streamlit run app.py       # open the dashboard
```

## Data

FD001 from NASA's C-MAPSS dataset: 100 engines run to failure for training, and 100 engines cut off before failure for testing. The data files are not stored here; `download_data.py` fetches them.

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008.
