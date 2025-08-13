from audio_separator.separator import Separator
from typing import List
from lib.audio.stem.base import Stems
import tempfile

used_separator_models = {
    'step1': 'model_bs_roformer_ep_317_sdr_12.9755.ckpt',
    'step2': 'mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt',
}

def stem_separate_audio(
    audio_path: str, 
    model_dir: str,
    model_filename: str,
    output_format: str = 'wav' 
) -> Stems:
    """ Stem separate audio
    Args:
        audio_path (str): Path to the video audio file
        model_dir (str): Directory where the separator models are stored
        model_filename (str): Name of the model to use
        output_format (str): Output format for the stems (default: 'wav')
    Returns:
        Stems: Dictionary with the paths to the stems
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        separator = Separator(
            output_format=output_format, 
            output_dir=tmpdir,
            model_file_dir=model_dir,
        )

    stems = Stems(
        bg=None,
        dialog=None,
    )

    # Load an ML model (if unspecified, defaults to 'model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt')
    # To get list of models: audio-separator --list_models
    # model recommendations: https://github.com/nomadkaraoke/python-audio-separator/discussions/133
    # latest updates: https://docs.google.com/document/d/17fjNvJzj8ZGSer7c7OFe_CNfUKbAxEh_OBv94ZdRG5c/edit?tab=t.0
    separator.load_model(
        # model_filename='UVR-MDX-NET_Main_438.onnx' # VIP model, intended by Anjok07 for access by paying subscribers only
        # model_filename='UVR-MDX-NET-Inst_HQ_3.onnx'
        # melband_roformer_instvox_duality_v2.ckpt might be the new best model (but has some noise in vocals)
        model_filename=model_filename
    )

    # perform the separation on specific audio files
    # make sure models are available inside model_dir and pre-downloaded

    print("Stem separation starting...")

    output_filepaths: List[str] = separator.separate(audio_path)

    # iterate over the output files, find 'dialog' and 'bg' in file name (case insensitive), assign to stems dict   
    for filepath in output_filepaths:
        if 'instrumental' in filepath.lower():
            stems['bg'] = tmpdir + '/' + filepath
        if 'vocals' in filepath.lower():
            stems['dialog'] = tmpdir + '/' + filepath

    print("Stem separation finished.")
    
    return stems