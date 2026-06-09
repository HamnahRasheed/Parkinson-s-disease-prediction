import pandas as pd

df = pd.read_csv("parkinson_disease.csv")
print(df.columns.tolist())

print("Range of 'numPulses':")
print("Min:", df['numPulses'].min())
print("Max:", df['numPulses'].max())