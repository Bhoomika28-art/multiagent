import os
import sys

# Ensure MultiAgent_Research_System-main is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sub_dir = os.path.join(current_dir, "MultiAgent_Research_System-main")
if sub_dir not in sys.path:
    sys.path.insert(0, sub_dir)

if __name__ == "__main__":
    from main import main
    main()
