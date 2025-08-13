import traceback
from typing import List, Dict, Union

from lib.audio.stem.base import Stems, StemResult

from lib.s3_client import S3File
from lib.services.asset import get_derived_assets
from lib.modal.exceptions import CriticalProcessingError
from lib.inngest.inngest_events import EvtProcessSrcMedia
from lib.services.asset_types import AssetStatus, AssetSubType, Asset

import modal
from lib.modal.common import app, volume_media, secrets

from lib.app_logger import get_logger
logger = get_logger(__name__)

# create a persistent volume for stem models
stem_models_volume = modal.Volume.from_name("stem-models-cache", create_if_missing=True)
separator_model_dir = "/audio-separator-models"

base_stem_image = (
    modal.Image
        .debian_slim(python_version="3.10")
        .apt_install("ffmpeg")
        .pip_install("python-dotenv")
        .pip_install("audio-separator[gpu]", "boto3[crt]", "modal", "python-ffmpeg")
        .workdir("/app")
        .pip_install("prisma", "pydantic==2.10.5")
        .add_local_dir("prisma", "/app/prisma", copy=True)
        .run_commands(
            "prisma generate && rm -rf /app/node_modules /app/package-lock.json /app/package.json",
        )
        .add_local_python_source("main")
)

VOLUME_MOUNT = "/vol"

@app.function(
    image=base_stem_image,
    timeout=3600,
    retries=0,
    scaledown_window=30,
    secrets=secrets,
    volumes={
        VOLUME_MOUNT: volume_media,
        separator_model_dir: stem_models_volume
    },
    gpu=["A100-80GB", "H100"]
)
async def do_stem_separation(
    audio_input: Union[str, AssetSubType], 
    data: EvtProcessSrcMedia, 
    bg_asset: AssetSubType,
    dialog_asset: AssetSubType,
    model_filename: str,
    cleanup_volume: bool = False
) -> StemResult:
    import os
    import shutil
    import time
    import datetime
    from lib.audio.stem.utils import stem_separate_audio, used_separator_models
    from lib.ffmpeg_utils import ffmpegExtractAudio, ffprobeGetMediaInfo
    from lib.s3_client import s3_upload_files_in_parallel, s3_download_file, S3Defs
    from lib.services.asset import update_asset, update_asset_metadata, get_derived_assets_by_types

    start_time = time.time()

    try:
        logger.info("👉 Stem separation started...")

        # determine working directory based on input type
        cwd = f"{data.asset_id}"
        if isinstance(audio_input, AssetSubType):
            cwd = f"{data.asset_id}_stems"
        
        cwd_volume = f"{VOLUME_MOUNT}/{cwd}"

        def get_relative_path(path: str) -> str:
            return path.replace(f"{VOLUME_MOUNT}/", "", 1)
        
        # create working directory
        os.makedirs(cwd_volume, exist_ok=True)
        logger.info(f"Using working directory: {cwd_volume}")

        # check if stems are already available so we can just copy to volume and return
        stem_assets: List[Asset] = await get_derived_assets_by_types(
            parent_id=data.asset_id,
            subtypes=[bg_asset, dialog_asset]
        )

        pending_assets = [a for a in stem_assets if a.status == AssetStatus.PENDING]

        if not pending_assets:
            logger.info("No pending stems to create, copying existing ones to volume and returning...")
            logger.info(f"♻️ Reuse existing stems: {', '.join(a.subtype for a in stem_assets)}")

            vol_paths = {
                bg_asset.value: f"{cwd_volume}/{bg_asset.value}.wav",
                dialog_asset.value: f"{cwd_volume}/{dialog_asset.value}.wav"
            }

            for asset in stem_assets:
                vol_path = vol_paths[asset.subtype]
                try:
                    s3_download_file(
                        bucket=S3Defs.BUCKET,
                        key=asset.path,
                        local_file_path=vol_path
                    )
                except Exception as e:
                    logger.error(f"Failed to download existing stem {asset.subtype}: {e}")
                    raise CriticalProcessingError(f"Failed to download existing stem: {e}") from e

            volume_media.commit()

            return StemResult(
                stems=Stems(
                    bg=vol_paths[bg_asset.value],
                    dialog=vol_paths[dialog_asset.value],
                ),
                s3_files=[]
            )

        # check if stem models are already downloaded
        models_exist = True
        for key, model in used_separator_models.items():
            model_path = os.path.join(separator_model_dir, model)
            if not os.path.exists(model_path):
                models_exist = False
                break
        
        # if models don't exist, download them
        # note: this will be done only once!
        if not models_exist:
            logger.info("Stem models not found in volume, downloading them now for all subsequent runs...")
            download_stem_models.remote()
            logger.info("Stem models downloaded successfully")
        else:
            logger.info("Stem models found in volume, skipping download...")

        if isinstance(audio_input, AssetSubType):
            assets = await get_derived_assets(
                parent_id=data.asset_id,
                subtype=audio_input,
                status=AssetStatus.AVAILABLE
            )

            if not assets:
                raise CriticalProcessingError(f"❌ No available assets found for {audio_input}")

            timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            audio_path = f"{cwd_volume}/{data.asset_id}_{timestamp}_stem.wav"

            s3_download_file(
                bucket=S3Defs.BUCKET,
                key=assets[0].path,
                local_file_path=audio_path
            )
            volume_media.commit()
        else:
            audio_path = audio_input

        # ensure audio is at most stereo (might be 5.1)
        media_info = ffprobeGetMediaInfo(audio_path)

        if (media_info['audio'][0]['channels'] > 2):
            logger.info(f"Audio has {media_info['audio'][0]['channels']} channels, converting to stereo...")
            new_audio_path = f"{audio_path}.2ch.wav"
            ffmpegExtractAudio(audio_path, new_audio_path, forceChannels=2)
            audio_path = new_audio_path

        volume_media.reload()

        stems: Stems = stem_separate_audio(
            audio_path=audio_path, 
            model_dir=separator_model_dir, 
            model_filename=model_filename,
            output_format='wav'
        )

        stem_type_mapping: Dict[str, AssetSubType] = {
            'bg': bg_asset,
            'dialog': dialog_asset,
        }

        # move stems to volume
        for stem in stems:
            vol_path = f"{cwd_volume}/{stem_type_mapping[stem].value}.wav"
            shutil.copyfile(stems[stem], vol_path)
            stems[stem] = vol_path

        s3_files: list[S3File] = []

        # stem_separate_audio produces wav files
        # create mp3 versions which are used in the app for playback (less data transfer for users)
        mp3_stems = {}
        for stem in stems:
            if stems[stem] is None:
                continue
            mp3_stems[stem] = stems[stem].replace('.wav', '.mp3')
            # TODO: run in parallel?
            ffmpegExtractAudio(stems[stem], mp3_stems[stem])

        for stem_type, stem_path in stems.items():
            if stem_path is None:
                continue
            
            asset_subtype = stem_type_mapping.get(stem_type)
            if not asset_subtype:
                continue

            pending_asset = next((a for a in pending_assets if a.subtype == asset_subtype), None)
            if not pending_asset:
                continue

            s3_files.append({
                'key': pending_asset.path.lstrip('/'),
                'filename': stem_path,
                'extra_args': {
                    'ContentType': 'audio/wav',
                }
            })
            
            # upload MP3 file to the same location as WAV file
            if stem_type in mp3_stems and mp3_stems[stem_type] is not None:
                mp3_path = pending_asset.path.lstrip('/').replace('.wav', '.mp3')
                s3_files.append({
                    'key': mp3_path,
                    'filename': mp3_stems[stem_type],
                    'extra_args': {
                        'ContentType': 'audio/mpeg',
                    }
                })

            audio_duration = ffprobeGetMediaInfo(stem_path)['audio'][0]['duration']
            await update_asset(
                pending_asset.id, 
                status=AssetStatus.AVAILABLE, 
                duration=float(audio_duration), 
                size=os.path.getsize(stem_path)
            )
            
            await update_asset_metadata(
                pending_asset.id, 
                {"has_mp3": True}
            )
            
            logger.info(f"✅ Fulfilled pending {asset_subtype.value} asset")
            
        volume_media.commit()

        if s3_files:
            s3_upload_files_in_parallel(S3Defs.BUCKET, s3_files)

        # cleanup source audio file
        if isinstance(audio_input, AssetSubType):
            try:
                volume_media.reload()
                logger.info(f"Cleanup: Removing audio file: {audio_path}")
                volume_media.remove_file(get_relative_path(audio_path))
                volume_media.commit()
            except Exception as e:
                logger.error(f"Cleanup: Error removing audio file: {str(e)}")
        
        # cleanup stems
        if cleanup_volume:
            try:
                volume_media.reload()
                for stem in stems:
                    logger.info(f"Cleanup: Removing stem file: {stems[stem]}")
                    volume_media.remove_file(get_relative_path(stems[stem]))
                for stem in mp3_stems:
                    logger.info(f"Cleanup: Removing stem file: {mp3_stems[stem]}")
                    volume_media.remove_file(get_relative_path(mp3_stems[stem]))
                volume_media.commit()
            except Exception as e:
                logger.error(f"Cleanup: Error removing stem files: {str(e)}")

        logger.info(f"\nStems separation duration: {(time.time() - start_time):.2f} seconds")
        logger.info("🏁 Stems separation completed!")

    except Exception as e:
        logger.error(f'❌ Failed to perform stems separation: {traceback.format_exc()}, {e}')
        raise CriticalProcessingError(f"❌ Failed to perform stems separation: {traceback.format_exc()}, {e}") from e

    return StemResult(
        stems=stems,
        s3_files=s3_files
    )

# Function to download stem models independently. This is to avoid
# downloading models as part of image build.
# run locally:
# export MODAL_ENVIRONMENT=local-us (or main)
# modal run lib/modal/media_processor.py::download_stem_models
@app.function(
    image=base_stem_image,
    timeout=1800,
    retries=0,
    scaledown_window=30,
    secrets=secrets,
    volumes={separator_model_dir: stem_models_volume}
)
def download_stem_models():
    import os
    from audio_separator.separator import Separator
    from lib.audio.stem.utils import used_separator_models

    os.makedirs(separator_model_dir, exist_ok=True)

    s = Separator(model_file_dir=separator_model_dir)
    logger.info("Downloading and initializing stem separation models...")
    for key, model in used_separator_models.items():
        s.load_model(model_filename=model)

    return "Models downloaded successfully"