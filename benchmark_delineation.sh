#arrhythmia specific benchmark
python benchmark_delineation.py --method ALADIN --dataset VAL --perarrhythmia
python benchmark_delineation.py --method Martinez --dataset VAL --perarrhythmia
python benchmark_delineation.py --method Jiminez --dataset VAL --perarrhythmia
python benchmark_delineation.py --method SemiSegECG --semiseg-backbone vit_tiny --semiseg-algorithm stpp --dataset VAL --perarrhythmia
python benchmark_delineation.py --method OpenECG --dataset VAL --perarrhythmia

python benchmark_delineation.py --method ALADIN --dataset RDB --perarrhythmia
python benchmark_delineation.py --method Martinez --dataset RDB --perarrhythmia
python benchmark_delineation.py --method Jiminez --dataset RDB --perarrhythmia
python benchmark_delineation.py --method SemiSegECG --semiseg-backbone vit_tiny --semiseg-algorithm stpp --dataset RDB --perarrhythmia

# note: DelineatorSwitchAndCompose (Jiminez), SemiSegECG and OpenECG were trained on LUDB, so their LUDB results are not out-of-sample
python benchmark_delineation.py --method ALADIN --dataset LUDB --perarrhythmia
python benchmark_delineation.py --method Martinez --dataset LUDB --perarrhythmia
python benchmark_delineation.py --method Jiminez --dataset LUDB --perarrhythmia
python benchmark_delineation.py --method SemiSegECG --semiseg-backbone vit_tiny --semiseg-algorithm stpp --dataset LUDB --perarrhythmia
python benchmark_delineation.py --method OpenECG --dataset LUDB --perarrhythmia
python benchmark_delineation.py --method Jiminez --dataset LUDB --perarrhythmia --jimenez-out-of-fold

#generate supplementary table 1
python paper/generate_results_tables.py --dataset VAL
python paper/generate_results_tables.py --dataset RDB
python paper/generate_results_tables.py --dataset LUDB
