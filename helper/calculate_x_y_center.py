import pandas as pd

# Read the CSV file
df = pd.read_csv('/home/jye/03_Develop/KIOS/monitoring_tools/src/speed_estimation/uav3_info_dev.csv')

# Calculate the center of each bounding box
df['x'] = (df['x_min'] + df['x_max']) / 2
df['y'] = (df['y_min'] + df['y_max']) / 2

# Save the updated DataFrame back to the CSV file
df.to_csv('/home/jye/03_Develop/KIOS/monitoring_tools/src/speed_estimation/uav1info_new.csv', index=False)
