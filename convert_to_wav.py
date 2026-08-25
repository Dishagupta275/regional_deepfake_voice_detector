import os
import sys
from pydub import AudioSegment


def convert_to_wav(input_file, output_file=None):
    """
    Converts an audio file to WAV format.

    Supported formats depend on FFmpeg and can include:
    MP3, M4A, AAC, OGG, FLAC, WMA, WAV, etc.
    """

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"File not found: {input_file}")

    # If output name is not provided
    if output_file is None:

        base_name = os.path.splitext(input_file)[0]

        output_file = base_name + "_converted.wav"

    # Load audio automatically
    audio = AudioSegment.from_file(input_file)

    # Convert/export as WAV
    audio.export(output_file, format="wav")

    print(f"Conversion successful!")
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")

    return output_file


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage:")
        print("python convert_to_wav.py <audio_file>")

    else:

        input_file = sys.argv[1]

        convert_to_wav(input_file)