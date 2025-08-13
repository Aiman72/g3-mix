from pydantic import BaseModel, Field, ValidationInfo, field_validator
from typing import Optional

class OVDipConfig(BaseModel):
    """ Reduce OV track (MnE) by dip dB value during dip in phase milliseconds 
        before VO track (speech dialog audio) reaches threshold dB value.
        Increase OV track (MnE) by dip dB value during dip out phase milliseconds
        after VO track (speech dialog audio) reaches threshold dB value.
        If the gap between dialog segments is less then gap value then
        do not increase OV track volume at all. """
    # how much to dip OV audio when dialog is active (legacy mixer)
    # dip cushion value in dB of how much VO and OV should be separated
    dip_db: float = Field(...) 
    dip_db_max: float = Field(-12.0) # what is the maximum possible dip level for OV audio
    dip_in_ms: int  = Field(...) # how fast the transition for OV dip in
    dip_out_ms: int = Field(...) # how fast the transition for OV dip out
    vo_thresh_db: int = Field(...) # dialog threshold dB value
    vo_gap_ms: float  = Field(...) # dialog silence that doesnt trigger OV dip adjustments
    class Config:
        extra = 'ignore'
        populate_by_name = True

class VOSegmentFadeConfig(BaseModel):
    """ Fade in and out for each speaker segment audio in milliseconds """
    fade_in_ms: int  = Field(...) # quick fade in for dialog segments to eliminate artifacts
    fade_out_ms: int = Field(...) # quick fade out for dialog segments to eliminate artifacts
    class Config:
        extra = 'ignore'
        populate_by_name = True

class NormalizeConfig(BaseModel):
    """ Normalised dialog loudness based on Netflix loudness spec
        ex. -27db LKFS +/- 2 LU 1770-1 """
    target_db: float = Field(...) # integrated loudness target dB value for normalisation
    class Config:
        extra = 'ignore'
        populate_by_name = True

class RenderAudioConfig(BaseModel):
    sample_rate: int = Field(...) # sample rate
    bit_depth: int = Field(...) # bit depth
    audio_format: str = Field(...) # audio format
    ov_dip_enable: Optional[bool] = Field(False) # do we dip OV audio to give some space to dialog
    vo_fade_enable: Optional[bool] = Field(False) # do we fade in and out each segment for artifacts removals
    normalize: Optional[bool] = Field(False) # do we normalise loudness of the final mix or not
    ov_dip_config: Optional[OVDipConfig] = Field(None) # OV dip config
    vo_fade_config: Optional[VOSegmentFadeConfig] = Field(None) # VO segment fade config
    normalize_config: Optional[NormalizeConfig] = Field(None) # normalize config
    
    @field_validator('ov_dip_config', 'vo_fade_config', 'normalize_config', mode='after')
    def validate_configs(cls, value, info: ValidationInfo):
        field_name = info.field_name
        
        if field_name == 'ov_dip_config' and info.data.get('ov_dip_enable') and value is None:
            raise ValueError("ov_dip_config must be provided when ov_dip_enable is True")
        
        elif field_name == 'vo_fade_config' and info.data.get('vo_fade_enable') and value is None:
            raise ValueError("vo_fade_config must be provided when vo_fade_enable is True")
        
        elif field_name == 'normalize_config' and info.data.get('normalize') and value is None:
            raise ValueError("normalize_config must be provided when normalize is True")
            
        return value
    
    class Config:
        extra = 'ignore'
        populate_by_name = True