import yt_dlp # python lib
from pydub import AudioSegment
import os

DOWNLOAD_DIR = 'downloades'
os.makedirs(DOWNLOAD_DIR,exist_ok = True)

#audio file form youtube is downloaded and converted to wav format using yt_dlp and ffmpeg. The function returns the path to the downloaded wav file.
def download_youtube_audio(url :str) ->str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "remote_components": ["ejs:github"],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)  # THIS is where the actual download happens.
        filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
    return filename    #Then why return it?   ,,, Because later you need to tell Whisper where the file is.

# two files in downloades folder are created, one is the original audio file and the other is the converted wav file. The original audio file is deleted after conversion to save space.
def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path) # download_youtube_audio is return type hai
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz monoaudio
    audio.export(output_path, format="wav")
    return output_path 


# this function takes a wav file path and chunks it into smaller segments of specified duration (in minutes). It returns a list of paths to the chunked audio files.
def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list: 
    audio = AudioSegment.from_wav(wav_path) #output of convert_to_wav is input to this function which is output_path
    chunk_ms = chunk_minutes * 60 * 1000 #milliseconds

    chunks = [] #returns a list of paths to the chunked audio files.

    for i, start in enumerate(range(0,len(audio),chunk_ms)):
        chunk = audio[start : start + chunk_ms] #u got the chunk of audio from start to start + chunk_ms
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path , format = "wav") # it exports the chunk to a new wav file with a name indicating its order in the sequence of chunks.  

        chunks.append(chunk_path)# it appends the path of the newly created chunk to the chunks list.
    
    return chunks

# this function takes a source string (either a YouTube URL or a local file path) and processes it to produce a list of audio chunks. It first checks if the source is a URL or a local file, downloads or converts the audio accordingly, and then chunks the audio into smaller segments.
def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks


