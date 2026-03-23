import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["CC"]  = "gcc"
os.environ["CXX"] = "g++"
import sys
sys.path.append("/gemini/code/ICLR2026/ARPC")

import torch, torchvision
torch.cuda.set_device(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import json
import argparse
from tools.run_infinity import *
import lpips
from compression.util import *
from compression.sender import encoding
from compression.reciever import decompress_cfg, decoding

def calculate_lpips(img1, img2, device=0):
    lpips_fn = lpips.LPIPS(net='vgg').to(device)
    image1_tensor = torch.tensor(np.array(img1)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    image2_tensor = torch.tensor(np.array(img2)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    distance = lpips_fn(image1_tensor.to(device), image2_tensor.to(device))
    return distance.item()

def calculate_psnr(img1, img2, max_val=255.):
    """
    Based on `tf.image.psnr`
    https://www.tensorflow.org/api_docs/python/tf/image/psnr
    """
    float_type = 'float64' 

    img1 = img1.astype(float_type)
    img2 = img2.astype(float_type)
    mse = np.mean(np.square(img1 - img2), axis=(0, 1, 2))
    # print(mse)
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse)
    return psnr

def compress(args, vae, scale_schedule, scale_q, infinity, text_tokenizer, text_encoder, img_path, text):
    inp_B3HW = load_img(img_path, args)
    raw_features, _, _ = vae.encode_for_raw_features(inp_B3HW.to(device), scale_schedule=scale_schedule)
    x_BLC_wo_prefix, gt_ms_idx_Bl = mask_quant(vae, scale_q, raw_features, device)
    # trans_list, help_list, bpp = encoding(args, infinity, vae, scale_schedule, text, text_tokenizer, text_encoder, gt_ms_idx_Bl)

    # return trans_list, help_list, bpp, gt_ms_idx_Bl
    return gt_ms_idx_Bl

def decode_from_indices_demo(vae, all_indices, scale_schedule, label_type):
    summed_codes = None

    for lvl, idx_Bl in enumerate(all_indices):
        h, w = scale_schedule[lvl]

        # idx_Bl:
        #   int_label: [B, L]
        #   bit_label: [B, L, nbits]
        if idx_Bl.dim() == 3:
            B, L = idx_Bl.shape[0], idx_Bl.shape[1]
        elif idx_Bl.dim() == 2:
            B, L = idx_Bl.shape[0], idx_Bl.shape[1]
        elif idx_Bl.dim() == 1:
            B, L = 1, idx_Bl.shape[0]
        else:
            raise ValueError(f"Unsupported idx shape: {tuple(idx_Bl.shape)}")

        if L != h * w:
            raise ValueError(
                f"Level {lvl}: L={L} != h*w={h*w}, idx shape={tuple(idx_Bl.shape)}, hw=({h},{w})"
            )

        codes = vae.quantizer.lfq.indices_to_codes(idx_Bl, label_type)

        if codes.dim() == 3 and codes.shape[0] == B and codes.shape[2] == L:
            codes = codes.contiguous().view(B, codes.shape[1], 1, h, w)

        elif codes.dim() == 3 and codes.shape[0] == B and codes.shape[1] == L:
            codes = codes.permute(0, 2, 1).contiguous().view(B, -1, 1, h, w)

        elif codes.dim() == 4 and codes.shape[-2:] == (h, w):
            codes = codes.unsqueeze(-3)

        elif codes.dim() == 5 and codes.shape[-3] == 1 and codes.shape[-2:] == (h, w):
            pass

        else:
            raise ValueError(
                f"Unsupported codes shape: {tuple(codes.shape)} for level={lvl}, hw=({h},{w})"
            )

        target_h, target_w = scale_schedule[-1]
        codes_up = F.interpolate(
            codes,
            size=(1, target_h, target_w),
            mode=vae.quantizer.z_interplote_up,
        )

        summed_codes = codes_up if summed_codes is None else summed_codes + codes_up

    assert summed_codes.shape[-3] == 1, f"Unexpected summed_codes shape: {tuple(summed_codes.shape)}"

    x_recon = vae.decoder(summed_codes.squeeze(-3))
    x_recon = torch.clamp(x_recon, min=-1, max=1)
    return summed_codes, x_recon

def decompress(
    args,
    infinity,
    vae,
    scale_schedule,
    text,
    text_tokenizer,
    text_encoder,
    gt_ms_idx_Bl,
    rec_path,
    device,
    h=None,
    w=None,
):
    os.makedirs(rec_path, exist_ok=True)

    results_data = []
    scale_schedule_hw = [(hh, ww) for (_, hh, ww) in scale_schedule]
    label_type = "bit_label" if args.use_bit_label else "int_label"

    print("=" * 80)
    print("Debug info in decompress()")
    print("Number of levels:", len(gt_ms_idx_Bl))
    print("scale_schedule_hw:", scale_schedule_hw)
    print("=" * 80)

    for k, idx in enumerate(gt_ms_idx_Bl):
        hh, ww = scale_schedule_hw[k]
        idx_shape = tuple(idx.shape)

        if label_type == "bit_label":
            # 期望 [B, H*W, nbits]
            if len(idx_shape) == 3:
                B, L, nbits = idx_shape
                print(
                    f"[Level {k}] idx.shape={idx_shape}, "
                    f"L={L}, nbits={nbits}, expected_hw=({hh},{ww}), expected_L={hh*ww}"
                )
            else:
                print(
                    f"[Level {k}] idx.shape={idx_shape}, expected bit_label format [B, H*W, nbits]"
                )
        else:
            # 期望 [B, H*W]
            if len(idx_shape) == 2:
                B, L = idx_shape
                print(
                    f"[Level {k}] idx.shape={idx_shape}, "
                    f"L={L}, expected_hw=({hh},{ww}), expected_L={hh*ww}"
                )
            else:
                print(
                    f"[Level {k}] idx.shape={idx_shape}, expected int_label format [B, H*W]"
                )

    for gt_leak in range(len(gt_ms_idx_Bl)):
        sum_bit = 0
        for i in range(gt_leak + 1):
            sum_bit += gt_ms_idx_Bl[i].numel()

        bpp = sum_bit / 256 / 256

        cur_idx_list = gt_ms_idx_Bl[:gt_leak + 1]
        cur_scale_schedule_hw = scale_schedule_hw[:gt_leak + 1]

        print("-" * 80)
        print(f"Reconstructing gt_leak={gt_leak}")
        print("cur_scale_schedule_hw:", cur_scale_schedule_hw)

        for i, idx in enumerate(cur_idx_list):
            print(
                f"  level={i}, idx.shape={tuple(idx.shape)}, "
                f"target_hw={cur_scale_schedule_hw[i]}"
            )

        try:
            _, img = decode_from_indices_demo(
                vae,
                cur_idx_list,
                cur_scale_schedule_hw,
                label_type,
            )
        except Exception as e:
            print(f"[ERROR] decode_from_indices failed at gt_leak={gt_leak}")
            print(f"label_type={label_type}")
            print(f"cur_scale_schedule_hw={cur_scale_schedule_hw}")
            for i, idx in enumerate(cur_idx_list):
                print(f"  level={i}, idx.shape={tuple(idx.shape)}")
            raise e

        save_path = os.path.join(rec_path, f"{gt_leak}.png")
        torchvision.utils.save_image(img.cpu(), save_path)

        psnr, lpips = cal_score(gt_leak, rec_path, device)

        results_data.append(
            {
                "gt_leak": gt_leak,
                "bpp": bpp,
                "psnr": psnr,
                "lpips": lpips,
            }
        )

    results_df = pd.DataFrame(results_data)
    results_df.to_csv(os.path.join(rec_path, "results.csv"), index=False)

def cal_score(gt_leak, rec_path, device):
    std_img_path = os.path.join(rec_path, "ori.png")
    rec_img_path = os.path.join(rec_path, str(gt_leak) + ".png")

    std_img = cv2.imread(std_img_path)
    rec_img = cv2.imread(rec_img_path)

    std_img = cv2.cvtColor(std_img, cv2.COLOR_BGR2RGB)
    rec_img = cv2.cvtColor(rec_img, cv2.COLOR_BGR2RGB)

    if std_img.shape[:2] != rec_img.shape[:2]:
        print(f"[WARN] resize rec from {rec_img.shape[:2]} to {std_img.shape[:2]}")
        rec_img = cv2.resize(
            rec_img,
            (std_img.shape[1], std_img.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

    psnr = calculate_psnr(std_img, rec_img)
    lpips = calculate_lpips(std_img, rec_img, device)
    return psnr, lpips

if __name__ == "__main__":

    model_path='/data/sakana521/data/checkpoints/ARPC_codec/ar-ckpt-giter038K-ep49-iter368-last.pth'
    vae_path='/data/sakana521/data/weight/infinity_vae_d16.pth'
    text_encoder_ckpt = '/data/sakana521/data/weight'
    args=argparse.Namespace(
    pn='0.06M',
    model_path=model_path,
    cfg_insertion_layer=0,
    vae_type=16,
    vae_path=vae_path,
    add_lvl_embeding_only_first_block=1,
    use_bit_label=1,
    model_type='infinity_layer12',
    rope2d_each_sa_layer=1,
    rope2d_normalized_by_hw=2,
    use_scale_schedule_embedding=0,
    sampling_per_bits=1,
    text_encoder_ckpt=text_encoder_ckpt,
    text_channels=2048,
    apply_spatial_patchify=0,
    h_div_w_template=1.000,
    use_flex_attn=0,
    cache_dir='/dev/shm',
    enable_model_cache=0,
    checkpoint_type='torch',
    seed=0,
    bf16=0,
    rec_path='/data/sakana521/data/rec_img/2k256vaeonly'
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # load text encoder
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    # load vae
    vae = load_visual_tokenizer(args)
    # load infinity
    infinity = load_transformer(vae, args)

    json_data = []
    with open('/data/sakana521/data/2k/DIV2K_NEW.json', 'rt') as f:
        for line in f:
            json_data.append(json.loads(line))

    for data in json_data:
        img_path, text = data['img_path'], data['txt']
        rec_path = os.path.join(args.rec_path, img_path.split('/')[-1].replace(".png",""))
        if not os.path.exists(rec_path):
            os.mkdir(rec_path)
        inp_B3HW = load_img(img_path, args)
        b,c,h,w = inp_B3HW.shape
        h_div_w = h/w
        h_div_w_template_ = h_div_w_templates[np.argmin(np.abs(h_div_w_templates-h_div_w))]
        scale_schedule = dynamic_resolution_h_w[h_div_w_template_][args.pn]['scales']
        scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]
        scale_q = [(scale_schedule[i][0], scale_schedule[i][1], scale_schedule[i][2], int((i+1)//((len(scale_schedule)//3)+1)+2)) for i in range(len(scale_schedule))]
        torchvision.utils.save_image((inp_B3HW+1.0)/2.0, os.path.join(rec_path, "ori.png"))
        gt_ms_idx_Bl = compress(args, vae, scale_schedule, scale_q, infinity, text_tokenizer, text_encoder, img_path, text)
        decompress(args, infinity, vae, scale_schedule, text, text_tokenizer, text_encoder, gt_ms_idx_Bl, rec_path, device, h, w)
        # trans_list, help_list, bpp, gt_ms_idx_Bl = compress(args, vae, scale_schedule, scale_q, infinity, text_tokenizer, text_encoder, img_path, text)
        # decompress(args, infinity, vae, scale_schedule, text, text_tokenizer, text_encoder, gt_ms_idx_Bl, rec_path, trans_list, help_list, device)