import pandas as pd 
from statsmodels.tsa.arima.model import ARIMA 
import matplotlib.pyplot as plt 
file_path="C:\\Users\\ASUS\\OneDrive\\Documents\\ML Data Set\\airline_passengers.csv" 
df=pd.read_csv(file_path,parse_dates=['Month'],index_col='Month') 
df.index.freq='MS' 
model=ARIMA(df['Passengers'],order=(2,1,2)) 
model_fit=model.fit() 
forecast=model_fit.forecast(steps=1).iloc[0] 
print(f"Forecasted next value using ARIMA:{forecast:.2f}") 
plt.plot(df['Passengers'],label='Original Data') 
plt.plot(model_fit.fittedvalues,label='Fitted values') 
plt.legend() 
plt.title('ARIMA Forecasting on Airline Passengers') 
plt.show()
