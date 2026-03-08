import subprocess
import sys

def install_requirements():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def run_app():
    subprocess.run(["streamlit", "run", "app.py"])

if __name__ == "__main__":
    print("Installing requirements...")
    install_requirements()
    print("Starting Streamlit app...")
    run_app()
