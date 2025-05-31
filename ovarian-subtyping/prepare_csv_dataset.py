import os
import pandas as pd
import matplotlib.pyplot as plt

# Paths to the files
features_dict = '/vast/qtim/datasets/public/UBC-OCEAN/features/CONCH'
train_csv_path = '/autofs/vast/qtim/datasets/public/UBC-OCEAN/train.csv'
dataset_csv_path = '/autofs/vast/qtim/datasets/public/UBC-OCEAN/'

# Load the CSV
df = pd.read_csv(train_csv_path)

# Function to check the existence of the directory
def directory_exists(image_id):
    return os.path.isdir(os.path.join(features_dict, str(image_id)))

# Filter rows
df = df[df['image_id'].apply(directory_exists)]

# Map original labels to numeric labels
label_mapping = {label: idx for idx, label in enumerate(df['label'].unique())}
df['label'] = df['label'].map(label_mapping)

# Use original image_id as case_id and slide_id
df['case_id'] = df['image_id']
df['slide_id'] = df['image_id']

# Create multiclass version
df_multiclass = df[['case_id', 'slide_id', 'label']].copy()

# Generate histogram for multiclass balance
plt.figure(figsize=(10, 6))
ax = df_multiclass['label'].value_counts().plot(kind='bar')
plt.title('Multiclass Class Balance')
plt.xlabel('Label')
plt.ylabel('Count')

# Add counts above the bars
for p in ax.patches:
    ax.annotate(str(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center', xytext=(0, 10), textcoords='offset points')

plt.show()

# Save the DataFrame to CSV
multiclass_csv_path = os.path.join(dataset_csv_path, 'dataset.csv')
df_multiclass.to_csv(multiclass_csv_path, index=False)

print('completed')
