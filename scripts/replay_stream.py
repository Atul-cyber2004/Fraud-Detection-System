"""Replay historical CSV data or generate synthetic traffic as a live stream.

Usage:
    # Replay CSV
    python -m scripts.replay_stream --mode csv --data data/fraudTrain.csv --limit 1000

    # Synthetic stream (infinite)
    python -m scripts.replay_stream --mode synthetic --fraud-rate 0.035

    # Synthetic with fraud spike after 500 events
    python -m scripts.replay_stream --mode synthetic --fraud-rate 0.035 --spike-after 500
"""

import argparse
import logging
import time

from src.streaming.producer import StreamProducer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Stream transaction events")
    parser.add_argument(
        "--mode", choices=["csv", "synthetic"], default="synthetic",
        help="Data source: 'csv' to replay a file, 'synthetic' to generate",
    )
    parser.add_argument("--data", default="data/fraudTrain.csv", help="CSV path for csv mode")
    parser.add_argument("--limit", type=int, default=None, help="Max events to stream")
    parser.add_argument("--fraud-rate", type=float, default=0.035, help="Fraud rate for synthetic mode")
    parser.add_argument("--api-url", default=None, help="Override API URL")
    parser.add_argument("--speed", type=float, default=0.01, help="Seconds between events")
    parser.add_argument("--spike-after", type=int, default=None, help="Inject fraud spike after N events")
    parser.add_argument("--no-score", action="store_true", help="Skip API scoring (just push to Redis)")

    args = parser.parse_args()

    producer = StreamProducer(api_url=args.api_url)

    if args.mode == "csv":
        logger.info("Replaying CSV: %s", args.data)
        producer.replay_csv(
            csv_path=args.data,
            limit=args.limit,
            score=not args.no_score,
        )
    else:
        logger.info("Streaming synthetic transactions (fraud_rate=%.3f)", args.fraud_rate)

        if args.spike_after:
            # Stream normal traffic, then switch to spike
            from src.streaming.synthetic_generator import SyntheticTransactionGenerator
            gen = SyntheticTransactionGenerator(fraud_rate=args.fraud_rate)

            count = 0
            for txn in gen.stream(args.limit):
                if count == args.spike_after:
                    logger.warning("💥 FRAUD SPIKE ACTIVATED (rate → 15%%)")
                    gen.set_fraud_spike(True, rate=0.15)

                producer._publish_to_redis(txn)
                if not args.no_score:
                    result = producer._score_via_api(txn)
                    if result and count % 100 == 0:
                        logger.info(
                            "[%d] decision=%s prob=%.4f",
                            count, result.get("decision"), result.get("fraud_probability", 0),
                        )

                time.sleep(args.speed)
                count += 1
        else:
            producer.stream_synthetic(
                n=args.limit,
                fraud_rate=args.fraud_rate,
                score=not args.no_score,
            )

    producer.close()
    logger.info("Stream complete.")


if __name__ == "__main__":
    main()
