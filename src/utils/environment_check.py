import sys
import platform


def main() -> None:
    print("Agentic Retail Environment Check")
    print("=" * 40)
    print(f"Python version : {sys.version.split()[0]}")
    print(f"Python path    : {sys.executable}")
    print(f"Platform       : {platform.platform()}")


if __name__ == "__main__":
    main()