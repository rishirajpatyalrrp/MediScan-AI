"""MediScan AI entry point (expanded in later phases)."""
import config


def main() -> None:
    print("MediScan AI")
    print(config.DISCLAIMER)
    print(f"Project root: {config.BASE_DIR}")


if __name__ == "__main__":
    main()