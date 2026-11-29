import os
import sys

# Ensure MultiAgent_Research_System-main is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sub_dir = os.path.join(current_dir, "MultiAgent_Research_System-main")
if sub_dir not in sys.path:
    sys.path.insert(0, sub_dir)

# Import and run the app
app_file = os.path.join(sub_dir, "app.py")
with open(app_file, encoding="utf-8") as f:
    code = compile(f.read(), app_file, "exec")
    exec(code)
