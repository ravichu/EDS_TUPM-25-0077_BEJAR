import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =========================
# LOAD DATA
# =========================
def load_data():
    try:
        df = pd.read_csv("data/dataset_original.csv")
        print("Dataset loaded successfully.\n")
        return df

    except FileNotFoundError:
        print("ERROR: Dataset file not found.")
        return None

    except Exception as e:
        print("An error occurred while loading the dataset:")
        print(e)
        return None


# =========================
# CLEAN DATA
# =========================
def clean_data(df):

    print("Cleaning dataset...\n")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Important numeric columns
    numeric_columns = [
        'PROPERTY: grain size ($\\mu$m)',
        'PROPERTY: HV',
        'PROPERTY: UTS (MPa)',
        'PROPERTY: YS (MPa)'
    ]

    # Convert columns to numeric
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove rows ONLY if grain size or hardness is missing
    df = df.dropna(subset=[
        'PROPERTY: grain size ($\\mu$m)',
        'PROPERTY: HV'
    ])

    # Unique Filter Logic
    # Keep only FCC materials
    df = df[df['PROPERTY: Processing method'].notna()]

    # Save cleaned dataset
    df.to_csv("data/dataset_cleaned.csv", index=False)

    print("Dataset cleaned successfully.\n")

    return df

# =========================
# ANALYZE DATA
# =========================
def analyze_data(df):

    print("\nSTATISTICAL ANALYSIS\n")

    # Extract important columns
    grain_size = df['PROPERTY: grain size ($\\mu$m)']
    hardness = df['PROPERTY: HV']

    # Mean
    print("MEAN VALUES")
    print("Mean Grain Size:", np.mean(grain_size))
    print("Mean Hardness:", np.mean(hardness))

    # Median
    print("\nMEDIAN VALUES")
    print("Median Grain Size:", np.median(grain_size))
    print("Median Hardness:", np.median(hardness))

    # Standard Deviation
    print("\nSTANDARD DEVIATION")
    print("STD Grain Size:", np.std(grain_size))
    print("STD Hardness:", np.std(hardness))

    # Variance
    print("\nVARIANCE")
    print("Variance Grain Size:", np.var(grain_size))
    print("Variance Hardness:", np.var(hardness))

    # Correlation
    correlation = np.corrcoef(grain_size, hardness)[0, 1]

    print("\nCORRELATION")
    print("Correlation between Grain Size and Hardness:", correlation)

    # Outlier Detection using IQR
    Q1 = hardness.quantile(0.25)
    Q3 = hardness.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (hardness < lower_bound) |
        (hardness > upper_bound)
    ]

    print("\nOUTLIERS DETECTED:", len(outliers))


# =========================
# CREATE STATIC GRAPHS
# =========================
def create_static_graphs(df):

    grain_size = df['PROPERTY: grain size ($\\mu$m)']
    hardness = df['PROPERTY: HV']

    # -------------------------
    # HISTOGRAM
    # -------------------------
    plt.figure(figsize=(8,5))

    plt.hist(hardness, bins=10)

    plt.title("Hardness Distribution")
    plt.xlabel("Hardness (HV)")
    plt.ylabel("Frequency")

    plt.savefig("outputs/histogram_hardness.png")

    plt.close()

    # -------------------------
    # SCATTER PLOT
    # -------------------------
    plt.figure(figsize=(8,5))

    plt.scatter(grain_size, hardness)

    plt.title("Grain Size vs Hardness")
    plt.xlabel("Grain Size (μm)")
    plt.ylabel("Hardness (HV)")

    plt.savefig("outputs/scatter_grain_vs_hardness.png")

    plt.close()

    # -------------------------
    # BOXPLOT
    # -------------------------
    plt.figure(figsize=(6,5))

    plt.boxplot(hardness)

    plt.title("Hardness Boxplot")

    plt.savefig("outputs/boxplot_hardness.png")

    plt.close()

    print("\nStatic graphs created successfully.")

# =========================
# CREATE ANIMATIONS
# =========================
def create_animations(df):

    grain_size = df['PROPERTY: grain size ($\\mu$m)'].reset_index(drop=True)
    hardness = df['PROPERTY: HV'].reset_index(drop=True)

    # -----------------------------------
    # ANIMATION 1: HARDNESS TREND
    # -----------------------------------
    fig, ax = plt.subplots(figsize=(8,5))

    x_data = []
    y_data = []

    def update(frame):

        x_data.append(frame)
        y_data.append(hardness.iloc[frame])

        ax.clear()

        ax.plot(x_data, y_data)

        ax.set_title("Animated Hardness Trend")
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Hardness (HV)")

    ani = FuncAnimation(
        fig,
        update,
        frames=len(hardness),
        repeat=False
    )

    ani.save(
        "animations/hardness_animation.gif",
        writer="pillow",
        fps=5
    )

    plt.close()

    # -----------------------------------
    # ANIMATION 2: GRAIN SIZE DISTRIBUTION
    # -----------------------------------
    fig2, ax2 = plt.subplots(figsize=(8,5))

    def update_hist(frame):

        ax2.clear()

        ax2.hist(
            grain_size[:frame+1],
            bins=10
        )

        ax2.set_title("Animated Grain Size Distribution")
        ax2.set_xlabel("Grain Size (μm)")
        ax2.set_ylabel("Frequency")

    ani2 = FuncAnimation(
        fig2,
        update_hist,
        frames=len(grain_size),
        repeat=False
    )

    ani2.save(
        "animations/grain_size_animation.gif",
        writer="pillow",
        fps=5
    )

    plt.close()

    print("\nAnimations created successfully.")

# =========================
# MAIN PROGRAM
# =========================
def main():

    df = load_data()

    if df is not None:

        cleaned_df = clean_data(df)

        print("FIRST 5 ROWS OF CLEANED DATA:\n")
        print(cleaned_df.head())

        print("\nDATASET SHAPE:")
        print(cleaned_df.shape)

        analyze_data(cleaned_df)

        create_static_graphs(cleaned_df)

        create_animations(cleaned_df)


if __name__ == "__main__":
    main()