# Italian_GMPMs
This code enables the application of the developed GMPMs to predict AI, CAV, T90, ASI, SI, PGA/PGV, and EPA/EPV in Italy.

**1. Input data preparation**

Each model has its own folder containing an Excel file named New_data.xlsx, which is used to assign the input parameters for prediction. The file includes the following columns:
- Record_id: Record identifier (optional).
- event_id: Earthquake event identifier (optional).
- station_id: Recording station identifier (optional).
- Mw: Moment magnitude (required).
- HD (km): Hypocentral depth (required).
- FM_NF: Normal faulting indicator (1 = yes, 0 = no; required).
- FM_TF: Reverse faulting indicator (1 = yes, 0 = no; required).
- FM_SS: Strike-slip faulting indicator (1 = yes, 0 = no; required).
- RJB (km): Joyner-Boore distance (required).
- Vs30 (m/s): Time-averaged shear-wave velocity over the upper 30 m (required).

**2. Running the prediction code**

After assigning the input parameters in New_data.xlsx, open the corresponding Python script named Predict_XXX, where XXX represents the selected model (e.g., Predict_XGBoost). Select the desired IM for prediction in the script and run the code. No other code modifications are required.

**3. Example predictions**

Example prediction results are provided in the respective folders of each model. These examples can be used to verify the prediction process and validate the obtained results.
