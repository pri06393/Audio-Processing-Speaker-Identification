# import whisperx
# import torch
# import omegaconf
# from whisperx.diarize import DiarizationPipeline
# import os

# from dotenv import load_dotenv
# load_dotenv()

# from pipelines.preprocess import preprocess

# torch.serialization.add_safe_globals([
#     omegaconf.listconfig.ListConfig
# ])

# DEVICE = "cpu"

# def diarize_and_transcribe_bootstrap(audio_path: str):
#     device = "cpu"

#     # 1) Preprocess audio and get clean path
#     clean_path = preprocess(audio_path)

#     # 2) Load model
#     model = whisperx.load_model(
#         "large-v2",
#         device=device,
#         compute_type="int8"
#     )

#     # 3) Load clean audio
#     audio = whisperx.load_audio(clean_path)

#     # 4) Transcribe
#     result = model.transcribe(audio)

#     # 5) Diarize using clean file path
#     diarize_model = DiarizationPipeline(
#         use_auth_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
#         device=device
#     )

#     diarization = diarize_model(clean_path)

#     # 6) Assign speakers
#     result = whisperx.assign_word_speakers(
#         diarization,
#         result
#     )

#     return result["segments"]
# import whisperx
# import torch
# import omegaconf
# import os
# from whisperx.diarize import DiarizationPipeline
# from dotenv import load_dotenv

# from pipelines.preprocess import preprocess

# load_dotenv()

# torch.serialization.add_safe_globals([
#     omegaconf.listconfig.ListConfig
# ])

# DEVICE = "cpu"


# def merge_short_turns(segments, max_duration=0.6):
#     cleaned = []
#     for seg in segments:
#         duration = seg["end"] - seg["start"]
#         if cleaned and duration < max_duration:
#             seg["speaker"] = cleaned[-1]["speaker"]
#         cleaned.append(seg)
#     return cleaned


# def diarize_and_transcribe_bootstrap(audio_path: str):
#     device = DEVICE

#     
#     clean_path = preprocess(audio_path)


#     model = whisperx.load_model(
#         "large-v2",
#         device=device,
#         compute_type="int8"
#     )


#     audio = whisperx.load_audio(clean_path)


#     result = model.transcribe(
#         audio,
#         language="en",
#         batch_size=8,
        
#     )


#     diarize_model = DiarizationPipeline(
#         model_name="pyannote/speaker-diarization-3.1",
#         use_auth_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
#         device=device
#     )

#     diarization = diarize_model(
#         clean_path,
#         min_speakers=2,
#         max_speakers=2
#     )
#     print("DIARIZATION TYPE:", type(diarization))
#     print("DIARIZATION EMPTY:", diarization is None)
#     print("DIARIZATION CONTENT:")
#     print(diarization)


#     result = whisperx.assign_word_speakers(diarization, result)

#    
#     segments = merge_short_turns(result["segments"])

#     # result = whisperx.assign_word_speakers(diarization, result)
#     # words = result["words"]

#     # print(words[:20])

#     return segments
import whisperx
import torch
import omegaconf
import os
from whisperx.diarize import DiarizationPipeline
from dotenv import load_dotenv
from pipelines.preprocess import preprocess

load_dotenv()

torch.serialization.add_safe_globals([
    omegaconf.listconfig.ListConfig
])

DEVICE = "cpu"


def diarize_and_transcribe_bootstrap(audio_path: str):
    device = DEVICE

    clean_path = preprocess(audio_path)

    model = whisperx.load_model(
        "large-v2",
        device=device,
        compute_type="int8"    #
    )

    audio = whisperx.load_audio        (clean_path)                    #WhisperX provides alignment support

    
    result = model.transcribe(audio, language="en", batch_size=8)

    align_model, align_metadata = whisperx.load_align_model(
    language_code="en",
    device=device
    )

    result = whisperx.align(
    result["segments"],
    align_model,
    align_metadata,
    audio,
    device=device
    )



    
    diarize_model = DiarizationPipeline(
        model_name="pyannote/speaker-diarization-3.1",
        use_auth_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        device=device
    )

    diarization = diarize_model(
        clean_path,
        min_speakers=2,
        max_speakers=2
    )

    
    result = whisperx.assign_word_speakers(diarization, result)

    return result["segments"]

