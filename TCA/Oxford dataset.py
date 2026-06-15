import scipy.io
# Layer 1
# Replace 'path_to_file.mat' with the path to your .mat file
data = scipy.io.loadmat('/research/Oxford_Battery_Degradation_Dataset_1.mat')
print(data.keys())

# Structure of data for 'Cell1'
# As we can see it has cycles until 8200 (Layer 2)
cell1_data = data['Cell1']
print(type(cell1_data))
print(cell1_data.dtype)

# Layer 3
cycle_100_data = cell1_data['cyc0100'][0,0]
print(cycle_100_data.dtype)

# Extracting time and voltage from the 1-C charge phase of the 100th cycle to visualize the dataset
# Layer 4
time = cycle_100_data['C1ch'][0,0]['t'][0,0].flatten()
voltage = cycle_100_data['C1ch'][0,0]['v'][0,0].flatten()
voltage_discharge = cycle_100_data['C1dc'][0,0]['v'][0,0].flatten()
charge = cycle_100_data['C1ch'][0,0]['q'][0,0].flatten()
Temperature = cycle_100_data['C1ch'][0,0]['T'][0,0].flatten()

