import zipfile

with zipfile.ZipFile("asl-alphabet.zip", 'r') as zip_ref:
    zip_ref.extractall("dataset")

print("Extraction complete!")