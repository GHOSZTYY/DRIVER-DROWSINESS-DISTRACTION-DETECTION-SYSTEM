import os
import pygame
import time

# Anchor to the project root (this file lives at <root>/src/alerts/beep.py)
# so the sound files load regardless of the process's current working directory.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_ASSETS_DIR = os.path.join(_PROJECT_ROOT, 'assets')

# Initialize the audio mixer as soon as the file loads
pygame.mixer.init()

# Load the sound files we just generated into memory
sounds = {
    'low': pygame.mixer.Sound(os.path.join(_ASSETS_DIR, 'soft.wav')),
    'medium': pygame.mixer.Sound(os.path.join(_ASSETS_DIR, 'medium.wav')),
    'critical': pygame.mixer.Sound(os.path.join(_ASSETS_DIR, 'critical.wav'))
}

def play_beep(level: str):
    """Plays the corresponding alert sound."""
    if level in sounds:
        sounds[level].play()

# The Test Block!
if __name__ == "__main__":
    print("Testing medium alert...")
    play_beep('medium')
    
    # We need a tiny delay here just for the test, otherwise the script 
    # closes before the sound actually finishes playing!
    time.sleep(2)