import os

# This tells the computer where your folders are
cattle_dir = 'data/train/cattle'
buffalo_dir = 'data/train/buffalo'

# This checks if the folders exist and counts the files inside
if os.path.exists(cattle_dir) and os.path.exists(buffalo_dir):
    cattle_files = os.listdir(cattle_dir)
    buffalo_files = os.listdir(buffalo_dir)
    
    print(f"Success! I found {len(cattle_files)} cattle images.")
    print(f"Success! I found {len(buffalo_files)} buffalo images.")
    print("Your 'Proposed System' is ready for Phase 2!")
else:
    print("Error: I cannot find the folders. Check your folder names again.")