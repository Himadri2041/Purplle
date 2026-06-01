try:
    from .detect_track import main
except ImportError:  # pragma: no cover
    from pipeline.detect_track import main


if __name__ == "__main__":
    main()
