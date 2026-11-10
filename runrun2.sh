OUTPUT_DIR=$1

if [[ -z "$OUTPUT_DIR" ]]; then
    echo "Usage: $0 path/to/directory"
    exit 1
fi

./cleanup.sh

for i in {22..25}; do
    ./run_prisem.sh wdc_all_medium 10000 greedy Qwen/Qwen3.5-9B
    mv energy_report.csv "$OUTPUT_DIR/t${i}.csv"
done

mv allocation_*_10000.jsonl "$OUTPUT_DIR"/

python3 summarize_energy.py "$OUTPUT_DIR"