import os
from functools import partial
import timm
from .timm_wrapper import TimmCNNEncoder
import torch
from clam_utils.constants import MODEL2CONSTANTS
from clam_utils.transform_utils import get_eval_transforms
from torchvision import transforms
import open_clip
def has_CONCH():
    HAS_CONCH = False
    CONCH_CKPT_PATH = ''
    # check if CONCH_CKPT_PATH is set and conch is installed, catch exception if not
    try:
        from conch.open_clip_custom import create_model_from_pretrained
        # check if CONCH_CKPT_PATH is set
        if 'CONCH_CKPT_PATH' not in os.environ:
            raise ValueError('CONCH_CKPT_PATH not set')
        HAS_CONCH = True
        CONCH_CKPT_PATH = os.environ['CONCH_CKPT_PATH']
    except Exception as e:
        print(e)
        print('CONCH not installed or CONCH_CKPT_PATH not set')
    return HAS_CONCH, CONCH_CKPT_PATH

def has_TITAN():
    HAS_TITAN = False
    TITAN_TILE_CKPT_PATH = ''
    TITAN_SLIDE_CKPT_PATH = ''
    # check if TITAN_CKPT_PATH is set, catch exception if not
    try:
        # check if TITAN_CKPT_PATH is set
        if 'TITAN_TILE_CKPT_PATH' not in os.environ:
            raise ValueError('TITAN_TILE_CKPT_PATH not set')
        if 'TITAN_SLIDE_CKPT_PATH' not in os.environ:
            raise ValueError('TITAN_SLIDE_CKPT_PATH not set')
        HAS_TITAN = True
        TITAN_TILE_CKPT_PATH = os.environ['TITAN_TILE_CKPT_PATH']
        TITAN_SLIDE_CKPT_PATH = os.environ['TITAN_SLIDE_CKPT_PATH']
    except Exception as e:
        print(e)
    return HAS_TITAN, TITAN_TILE_CKPT_PATH, TITAN_SLIDE_CKPT_PATH

def has_UNI():
    HAS_UNI = False
    UNI_CKPT_PATH = ''
    # check if UNI_CKPT_PATH is set, catch exception if not
    try:
        # check if UNI_CKPT_PATH is set
        if 'UNI_CKPT_PATH' not in os.environ:
            raise ValueError('UNI_CKPT_PATH not set')
        HAS_UNI = True
        UNI_CKPT_PATH = os.environ['UNI_CKPT_PATH']
    except Exception as e:
        print(e)
    return HAS_UNI, UNI_CKPT_PATH

def has_Virchow():
    HAS_Virchow = False
    Virchow_CKPT_PATH = ''
    # check if Virchow_CKPT_PATH is set, catch exception if not
    try:
        # check if Virchow_CKPT_PATH is set
        if 'Virchow_CKPT_PATH' not in os.environ:
            raise ValueError('Virchow_CKPT_PATH not set')
        HAS_Virchow = True
        Virchow_CKPT_PATH = os.environ['Virchow_CKPT_PATH']
    except Exception as e:
        print(e)
    return HAS_Virchow, Virchow_CKPT_PATH

def has_Virchow2():
    HAS_Virchow2 = False
    Virchow2_CKPT_PATH = ''
    # check if Virchow2_CKPT_PATH is set, catch exception if not
    try:
        # check if Virchow2_CKPT_PATH is set
        if 'Virchow2_CKPT_PATH' not in os.environ:
            raise ValueError('Virchow2_CKPT_PATH not set')
        HAS_Virchow2 = True
        Virchow2_CKPT_PATH = os.environ['Virchow2_CKPT_PATH']
    except Exception as e:
        print(e)
    return HAS_Virchow2, Virchow2_CKPT_PATH

def has_ProvGigapath():
    HAS_ProvGigapath = False
    ProvGigapath_TILE_CKPT_PATH = ''
    ProvGigapath_SLIDE_CKPT_PATH = ''
    # check if ProvGigapath_CKPT_PATH is set, catch exception if not
    try:
        # check if ProvGigapath_CKPT_PATH is set
        if 'ProvGigapath_TILE_CKPT_PATH' not in os.environ:
            raise ValueError('ProvGigapath_TILE_CKPT_PATH not set')
        if 'ProvGigapath_SLIDE_CKPT_PATH' not in os.environ:
            raise ValueError('ProvGigapath_SLIDE_CKPT_PATH not set')
        HAS_ProvGigapath = True
        ProvGigapath_TILE_CKPT_PATH = os.environ['ProvGigapath_TILE_CKPT_PATH']
        ProvGigapath_SLIDE_CKPT_PATH = os.environ['ProvGigapath_SLIDE_CKPT_PATH']
    except Exception as e:
        print(e)
    return HAS_ProvGigapath, ProvGigapath_TILE_CKPT_PATH, ProvGigapath_SLIDE_CKPT_PATH
        
def get_encoder(model_name, target_img_size=224):
    print('loading model checkpoint')
    if model_name == 'resnet50_trunc':
        model = TimmCNNEncoder()
    elif model_name == 'UNI':
        HAS_UNI, UNI_CKPT_PATH = has_UNI()
        assert HAS_UNI, 'UNI is not available'
        model = timm.create_model("vit_large_patch16_224",
                            init_values=1e-5, 
                            num_classes=0, 
                            dynamic_img_size=True)
        model.load_state_dict(torch.load(UNI_CKPT_PATH, map_location="cpu"), strict=True)
    elif model_name == 'CONCH':
        HAS_CONCH, CONCH_CKPT_PATH = has_CONCH()
        assert HAS_CONCH, 'CONCH is not available'
        from conch.open_clip_custom import create_model_from_pretrained
        model, _ = create_model_from_pretrained("conch_ViT-B-16", CONCH_CKPT_PATH)
        model.forward = partial(model.encode_image, proj_contrast=False, normalize=False)
    elif model_name == 'Virchow':
        HAS_Virchow, Virchow_CKPT_PATH = has_Virchow()
        assert HAS_Virchow, 'Virchow is not available'
        from timm.layers import SwiGLUPacked
        model = timm.create_model("hf-hub:paige-ai/Virchow", pretrained=True, mlp_layer=SwiGLUPacked,
                                  act_layer=torch.nn.SiLU)
        if not os.path.isfile(Virchow_CKPT_PATH):
            torch.save(model.state_dict(), Virchow_CKPT_PATH)
            print('saved encoder')
        # model.load_state_dict(torch.load(Virchow_CKPT_PATH, map_location="cpu"), strict=True)
    elif model_name == 'Virchow2':
        HAS_Virchow2, Virchow2_CKPT_PATH = has_Virchow2()
        assert HAS_Virchow2, 'Virchow2 is not available'
        from timm.layers import SwiGLUPacked
        model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked,
                                  act_layer=torch.nn.SiLU)
        if not os.path.isfile(Virchow2_CKPT_PATH):
            torch.save(model.state_dict(), Virchow2_CKPT_PATH)
            print('saved encoder')
        # model.load_state_dict(torch.load(Virchow2_CKPT_PATH, map_location="cpu"), strict=True)
    elif model_name == 'ProvGigapath':
        HAS_ProvGigapath, ProvGigapath_TILE_CKPT_PATH, ProvGigapath_SLIDE_CKPT_PATH = has_ProvGigapath()
        assert HAS_ProvGigapath, 'ProvGigapath is not available'
        from gigapath.pipeline import load_tile_slide_encoder
        tile_encoder, slide_encoder_model = load_tile_slide_encoder(local_tile_encoder_path=ProvGigapath_TILE_CKPT_PATH, local_slide_encoder_path=ProvGigapath_SLIDE_CKPT_PATH, global_pool=True)
        # tile_encoder, slide_encoder_model = load_tile_slide_encoder(global_pool=True)
        # print('saving')
        # if not os.path.isfile(ProvGigapath_TILE_CKPT_PATH.replace('.pth', '_param.pth')):
        #     torch.save( tile_encoder.state_dict(), ProvGigapath_TILE_CKPT_PATH.replace('.pth', '_param.pth'))
        #     torch.save(slide_encoder_model.state_dict(), ProvGigapath_SLIDE_CKPT_PATH.replace('.pth', '_param.pth'))
        #     torch.save(tile_encoder, ProvGigapath_TILE_CKPT_PATH.replace('.pth', '_all.pth'))
        #     torch.save(slide_encoder_model, ProvGigapath_SLIDE_CKPT_PATH.replace('.pth', '_all.pth'))
        # print('saved encoder')
    elif model_name == 'Quilt1m_clip':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained="/public_bme2/bme-dgshen/WeiqiLi/save/open_clip_pytorch_model.bin")
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
        model = clip_model
    elif model_name == 'TITAN':
        # from huggingface_hub import login
        # from transformers import AutoModel
        #
        # login()  # login with your User Access Token, found at https://huggingface.co/settings/tokens
        #
        # titan = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
        # conch, eval_transform = titan.return_conch()
        # model =conch
        HAS_TITAN, TITAN_TILE_CKPT_PATH, TITAN_SLIDE_CKPT_PATH = has_TITAN()
        assert HAS_TITAN, 'TITAN is not available'
        from pathlib import Path
        from transformers import AutoModel
        model_dir = str(Path(TITAN_SLIDE_CKPT_PATH).parent)
        titan = AutoModel.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            local_files_only=True,
        )
        conch, eval_transform = titan.return_conch(pretrained_model_path=TITAN_TILE_CKPT_PATH)
        tile_encoder, slide_encoder_model = conch, titan
    else:
        raise NotImplementedError('model {} not implemented'.format(model_name))

    print(rf'{model_name} model loaded')
    if model_name == 'ProvGigapath' or model_name == 'TITAN':
        # print(tile_encoder)
        # print(slide_encoder_model)
        constants = MODEL2CONSTANTS[model_name]
        img_transforms = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                # transforms.CenterCrop(224),
                transforms.ToTensor(),
                # transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])

        return tile_encoder, slide_encoder_model, img_transforms
    elif model_name == 'Quilt1m_clip':
        # print(model)
        constants = MODEL2CONSTANTS[model_name]
        img_transforms = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])

        return model, tokenizer, img_transforms
    else:
        # print(model)
        constants = MODEL2CONSTANTS[model_name]
        img_transforms = get_eval_transforms(mean=constants['mean'],
                                             std=constants['std'],
                                             target_img_size = target_img_size)

        return model, img_transforms
