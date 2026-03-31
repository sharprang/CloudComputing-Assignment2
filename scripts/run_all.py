import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

def main():
    print("=" * 60)
    print("PAGERANK & AI WEB CRAWLING - FULL PIPELINE")
    print("=" * 60)

    print("\n[Step 1] Checking datasets...")
    exec(open(os.path.join(ROOT, "scripts", "download_data.py")).read())

    exe_path = os.path.join(ROOT, "build", "Release", "pagerank.exe")
    if not os.path.exists(exe_path):
        print("\n[Step 2] Building C++ PageRank engine...")
        subprocess.run(["cmake", "-S", "cpp", "-B", "build",
                        "-G", "Visual Studio 17 2022"], cwd=ROOT, check=True)
        subprocess.run(["cmake", "--build", "build", "--config", "Release"],
                       cwd=ROOT, check=True)
    else:
        print("\n[Step 2] C++ executable already built.")

    print("\n[Step 3] Running PageRank on 10k dataset (power + closed form)...")
    out_10k = os.path.join(ROOT, "output", "pagerank_10k.csv")
    subprocess.run([exe_path,
                    "--dataset", os.path.join(ROOT, "data", "web-Google_10k.txt"),
                    "--output", out_10k,
                    "--method", "both",
                    "--damping", "0.85"], check=True)

    print("\n[Step 4] Running PageRank on full dataset (power iteration)...")
    out_full = os.path.join(ROOT, "output", "pagerank_full.csv")
    subprocess.run([exe_path,
                    "--dataset", os.path.join(ROOT, "data", "web-Google.txt"),
                    "--output", out_full,
                    "--method", "power",
                    "--damping", "0.85"], check=True)

    print("\n[Step 5] Running toy graph verification...")
    subprocess.run([sys.executable,
                    os.path.join(ROOT, "scripts", "verify_closedform.py")], check=True)

    print("\n[Step 6] Running crawling experiments...")
    from crawl_experiment import run_all as run_experiments
    run_experiments()

    print("\n[Step 7] Generating all figures...")
    from visualization import generate_all_figures
    generate_all_figures()

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Output directory: {os.path.join(ROOT, 'output')}")
    print(f"Figures: {os.path.join(ROOT, 'output', 'figures')}")


if __name__ == "__main__":
    main()
