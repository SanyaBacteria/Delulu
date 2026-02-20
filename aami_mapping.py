"""AAMI EC57 mapping from MIT-BIH annotation symbols to 5 superclasses."""

from config import CLASS_MAP, NON_BEAT_SYMBOLS, CLASS_NAMES


def symbol_to_aami(symbol):
    """Map a single MIT-BIH annotation symbol to AAMI class index.

    Returns:
        int: AAMI class index (0-4) or -1 if non-beat / unmapped symbol.
    """
    if symbol in NON_BEAT_SYMBOLS:
        return -1
    return CLASS_MAP.get(symbol, -1)


def get_class_name(class_idx):
    """Get AAMI class name from index."""
    return CLASS_NAMES[class_idx]


def print_mapping():
    """Print the full AAMI mapping table."""
    reverse = {}
    for sym, idx in CLASS_MAP.items():
        reverse.setdefault(idx, []).append(sym)

    print("AAMI Mapping:")
    for idx in range(len(CLASS_NAMES)):
        symbols = reverse.get(idx, [])
        print(f"  {CLASS_NAMES[idx]} (class {idx}): {symbols}")


if __name__ == "__main__":
    print_mapping()
