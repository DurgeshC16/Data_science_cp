"""Command-line interface for running Cascade-XID on CSV flow data."""

from __future__ import annotations

import argparse
import logging
import time
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.pipeline.cascade import load_cascade_from_artifacts, read_csv_rows

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Run the configured Tier-1/gate/Tier-2 cascade and write JSONL records."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="score a CSV with the full cascade")
    run_parser.add_argument("--sample-size", type=int, help="stratified processed-split sample size")
    run_parser.add_argument("--mock-throughput", action="store_true", help="measure throughput with a mock backend")
    run_parser.add_argument("--stats", type=Path, help="write aggregate statistics for this run")
    run_parser.add_argument("--samples-dir", type=Path, help="save local raw and validated Tier-2 outputs")
    run_parser.add_argument("--processed", action="store_true", help="score a preprocessed parquet split")
    run_parser.add_argument("--input", required=True, type=Path)
    run_parser.add_argument("--gate-profile", default="p10")
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument("--dataset", default=None)
    run_parser.add_argument("--config", default=None)
    run_parser.add_argument("--batch-size", type=int, default=None)
    run_parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    dataset = args.dataset or config.data.dataset
    if not dataset:
        logger.error("data.dataset is null; pass --dataset or configure data.dataset")
        return 2
    if not args.input.is_file():
        logger.error("input CSV does not exist: %s", args.input)
        return 2
    batch_size = args.batch_size or config.pipeline.batch_size
    try:
        backend = None
        if args.mock_throughput:
            from src.tier2.llm_backend import MockBackend

            response = ('{"classification":"Needs Human Review","explanation":"This is a throughput fixture. '
                        'The response carries no analytical findings. Review the real evidence separately.",'
                        '"attack_technique":null,"confidence":"Low","recommended_action":"Review the evidence."}')
            if not args.sample_size:
                raise ValueError("mock throughput requires --sample-size")
            backend = MockBackend([response] * args.sample_size, model_name="mock-throughput")
        pipeline = load_cascade_from_artifacts(
            dataset,
            args.gate_profile,
            config=config,
            backend=backend,
            tier2_concurrency=args.concurrency,
        )
        if args.stats:
            pipeline.run_stats_path = args.stats
        pipeline.sample_dir = args.samples_dir
        pipeline.processed_input = args.processed
        if args.sample_size is not None:
            if not args.processed or args.sample_size < 1:
                raise ValueError("--sample-size requires --processed and a positive size")
            frame = pd.read_parquet(args.input)
            if args.sample_size < len(frame):
                frame, _ = train_test_split(frame, train_size=args.sample_size, random_state=config.seed,
                                            stratify=frame["multiclass_label"])
            rows = iter(frame.to_dict("records"))
        elif args.processed:
            batches = pq.ParquetFile(args.input).iter_batches(batch_size=batch_size)
            rows = (row for batch in batches for row in batch.to_pylist())
        else:
            rows = read_csv_rows(args.input, batch_size)
        started = time.perf_counter()
        count = pipeline.write_jsonl(
            rows,
            args.out,
            batch_size=batch_size,
        )
        elapsed = time.perf_counter() - started
        stats = json.loads(pipeline.run_stats_path.read_text(encoding="utf8"))
        stats.update(elapsed_seconds=elapsed, flows_per_second=count/elapsed, input_name=args.input.name,
                     backend="mock-throughput" if args.mock_throughput else config.llm.backend)
        pipeline.run_stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as error:
        logger.error("Cascade run stopped: %s", error)
        return 1
    logger.info("Wrote %d schema-validated records to %s", count, args.out)
    logger.info("Run counters saved to %s", pipeline.run_stats_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
