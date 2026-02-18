# import h5py
# import numpy as np
# import os

# # Path to your HDF5 file
# HDF_FILE = "../fetch-any-quic/results/traces/monitored-traces.hdf"

# if not os.path.exists(HDF_FILE):
#     print(f"File not found: {HDF_FILE}")
# else:
#     with h5py.File(HDF_FILE, 'r') as f:
#         # Check the structure first
#         print("Root keys:", list(f.keys()))
        
#         if 'labels' in f and 'class' in f['labels']:
#             labels = np.array(f['labels']['class'])
#             unique_classes = np.unique(labels)
            
#             print(f"\nTotal labels: {len(labels)}")
#             print(f"Unique classes ({len(unique_classes)}): {unique_classes}")
#         else:
#             print("No 'labels/class' dataset found in this file.")

import h5py
import numpy as np

with h5py.File( "../fetch-any-quic/results/traces/monitored-traces.hdf", 'r') as f:
    # Get the labels dataset
    labels = f['labels'][:]
    
    # Extract URLs from the labels
    urls = labels['url']
    
    # Get unique URLs and decode them (they're stored as bytes)
    unique_urls = set(url.decode('utf-8') for url in urls)
    
    print(f"Total traces: {len(urls)}")
    print(f"Unique websites: {len(unique_urls)}")
    print(f"\nFirst 20 unique websites:")
    for i, url in enumerate(sorted(unique_urls)[:20], 1):
        print(f"  {i}. {url}")