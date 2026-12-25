
from pynwb import NWBHDF5IO

path = r"storage\datasets\659e1152-858a-4e1d-bfa5-1d90259ab2a9.nwb"

with NWBHDF5IO(path, "r") as io:
    nwb = io.read()

    print("INTERVAL TABLES:", list(nwb.intervals.keys()))

    for name, table in nwb.intervals.items():
        print("\nTABLE NAME:", name)
        print("ALL COLUMNS:", list(table.colnames))
        print("TOTAL ROWS:", len(table))

        df = table.to_dataframe()

        print("\nFIRST 3 ROWS:")
        print(df.head(3).to_string())
