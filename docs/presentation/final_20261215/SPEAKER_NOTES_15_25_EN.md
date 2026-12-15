# Slides 15–25 — prepared English speaker notes

Prepared in the presentation conversation. This is a preparation record, not a transcript of the actual delivery.
The cold-season h0 sentence incorporates the user's final wording expansion.

## 15. Region and season
These heatmaps show MAE improvement over baseline. During the cold season, the model’s current-hour estimates were slightly less accurate than the IDW baseline. Gangwon benefited in warm months, while Jeju often worsened, with only two sites.

## 16. SHAP1
Next, SHAP shows model reliance. Current domestic PM dominated, while Chinese inputs gained importance at longer horizons, especially in cold months.

## 17. SHAP2
Looking closer, upwind inputs 30 to 50 kilometres away had higher SHAP importance than downwind inputs. The gaps were larger at three and six hours, and in cold months.

## 18. Ablation
We then removed groups and retrained. Positive values mean higher MAE. Chinese inputs helped most at twelve hours, while wind, weather and terrain helped at three and six hours. Most h0 removals slightly lowered MAE, with current PM retained.

## 19. China under network thinning
Next, we reduced or compressed domestic inputs. This graph shows MAE reduction from Chinese inputs. Their benefit did not consistently increase.

## 20. High-PM episodes
For high-PM detection, CSI improved clearly only at three hours. At six and twelve hours, false-alarm ratios fell, but detection also declined. High concentrations remained underpredicted.

## 21. Comparison with published methods
Turning to published methods, our Modified IDW implementation did not outperform standard IDW. On our 12-site benchmark, LightGBM reduced h0 MAE by 4.8% against standard IDW.

## 22. Map service
We built a nationwide 5-km map using a domestic-only model. It supports hourly updates and shows current estimates, forecasts and uncertainty intervals.

## 23. Sensor removal
Users can also switch off stations. For example, without Jung-gu, the estimate was 28.4 against an observed 22, illustrating local sensitivity.

## 24. Conclusion
In conclusion, our model reduced forecast MAE by 6 to 10% against spatial persistence. Domestic PM dominated short horizons, while Chinese and weather inputs helped forecasts. Future work will test generalization and improve high-PM prediction.

## 25. Roles
Here are our team's contributions. Thank you for listening.
