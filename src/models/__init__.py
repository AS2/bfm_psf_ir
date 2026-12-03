from .psf_vae import FNOEncoder, CNNEncoder, PSFVAE
from .fno_attn_vae import FNOAttnVAE
from .freq_transformer import FrequencyTransformerEncoder
from .coeff_vae import CoeffVAE
from .freq_bert import FrequencyBERT
from .freq_bert_cells import FrequencyBERTCells
from .prob_psf import ProbPSFModel
from .otf_psf import OTFPSFModel
from .vit_otf_psf import ViTOTFPSFModel
from .deepblur import DeepBlurPSF
from .discriminator import PatchDiscriminator
from .coeff_regressor import CoeffRegressor
from .unet_psf import UNetPSF
from .psf_shape_vae import PSFShapeVAE


def build_model(a: dict):
    """Build the model described by a checkpoint/config dict."""
    if a.get("arch") == "coeff":
        return CoeffVAE(
            latent_dim=a.get("latent", 64),
            n_modes=a.get("n_modes", 20),
            size=a.get("psf_size", 161),
            width=a.get("width", 32),
        )
    if a.get("arch") == "psf_shape":
        return PSFShapeVAE(latent_dim=a.get("latent", 64), width=a.get("width", 32),
                           modes=a.get("decoder_modes", 32),
                           out_size=a.get("psf_size", 161),
                           encoder_modes=a.get("encoder_modes", 32))
    if a.get("arch") == "unet":
        return UNetPSF(out_size=a.get("psf_size", 161), width=a.get("width", 32))
    if a.get("arch") == "deepblur":
        return DeepBlurPSF(out_size=a.get("psf_size", 161),
                           decoder_width=a.get("decoder_width", 512))
    if a.get("arch") == "vit_otf":
        return ViTOTFPSFModel(latent_dim=a.get("latent", 64), d_model=a.get("d_model", 256),
                              depth=a.get("depth", 6), nhead=a.get("nhead", 8),
                              ffn=a.get("ffn", 1024), out_size=a.get("psf_size", 161),
                              q=a.get("q", 16))
    if a.get("arch") == "otf":
        return OTFPSFModel(latent_dim=a.get("latent", 64), width=a.get("width", 32),
                           out_size=a.get("psf_size", 161),
                           decoder_width=a.get("decoder_width", 256))
    if a.get("arch") == "prob":
        return ProbPSFModel(known_dim=a["known_dim"], coeff_dim=a.get("coeff_dim", 12),
                            width=a.get("width", 32), hidden=a.get("hidden", 256),
                            size=a.get("psf_size", 161))
    if a.get("arch") == "fno_attn":
        return FNOAttnVAE(
            latent_dim=a.get("latent", 64),
            width=a.get("width", 32),
            encoder_modes=a.get("encoder_modes", 32),
            decoder_width=a.get("decoder_width", 32),
            decoder_modes_h=a.get("decoder_modes_h", 16),
            decoder_modes_w=a.get("decoder_modes_w", 8),
        )
    return PSFVAE(
        encoder=a.get("encoder", "cnn"),
        meta_dim=a.get("meta_dim", 12),
        latent_dim=a.get("latent", 64),
        width=a.get("width", 32),
        fno_modes=a.get("fno_modes", 12),
        decoder=a.get("decoder", "cnn"),
        decoder_width=a.get("decoder_width", 64),
        decoder_prior=a.get("decoder_prior", True),
        deterministic=a.get("deterministic", False),
        decoder_modes=a.get("decoder_modes", 32),
    )


__all__ = ["CNNEncoder", "FNOEncoder", "PSFVAE", "FNOAttnVAE",
           "FrequencyTransformerEncoder", "CoeffVAE", "FrequencyBERT", "FrequencyBERTCells", "ProbPSFModel", "OTFPSFModel", "ViTOTFPSFModel", "DeepBlurPSF", "PatchDiscriminator", "CoeffRegressor", "UNetPSF", "PSFShapeVAE",
           "build_model"]
