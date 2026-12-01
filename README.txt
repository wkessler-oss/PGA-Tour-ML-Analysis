ISyE 562 PGA Tour Cut Prediction — refined Shiny application

1. Copy this folder to Desktop/I Sy E 562/PGA_Shiny_App (or another location).
2. If you have a compatible final_fit.rds, pga_master.rds, and course_data.rds, keep them in this folder.
3. Open app.R in RStudio and click Run App. Packages: shiny, dplyr, tidymodels, rpart, readr, tidyr.
4. If no cached .rds files exist, the app attempts to download the original 2025 source CSVs and tune a new tree; internet is needed.

REFINEMENTS
- Predict Cut selection explicitly identifies the inputs actually used.
- Results show the five model inputs and a collapsible view of the five recent tournament records.
- A model diagnostic warns if the saved tree has only one distinct prediction across sampled historical rows.
- Human Review keeps original vs revised inputs and predictions distinct.
- A separately labeled five-variable logistic regression sensitivity estimate remains an OPTIONAL complementary indicator built automatically from historical data; it is not the original two-variable baseline.
- Output is an uncalibrated model estimate based on available 2025 data, not a validated 2027 forecast.

Troubleshooting: check the RStudio Console if an error occurs. If the tree returns the same probability for different golfers, inspect Model Info; this can be normal same-leaf behavior or a near-constant fitted model. The app does not invent output changes.
