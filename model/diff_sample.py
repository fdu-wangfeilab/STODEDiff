import torch
from tqdm import tqdm
import numpy as np

def model_sample_stDiff_oneV4SP(model, device, dataloader, total_sample, time, is_condi, condi_flag, p1, p2):
    noise = []
    i = 0
    for   (x, cond, cond2)  in dataloader: 
        x = x.float().to(device)
        cond = cond.float().to(device)
        # cond2 = cond2.long().to(device)
        cond2 = cond2.float().to(device)
        t = torch.from_numpy(np.repeat(time, x.shape[0])).long().to(device)
        # celltype = celltype.to(device)
        if not is_condi:
            # print(cond.device)
            # print(total_sample.device)
            n = model(total_sample[i:i+len(x)], t , cond,None, condi_flag=condi_flag) 
        else:
            # print(cond.device)
            # print(total_sample.device)
            n = model(total_sample[i:i+len(x)], t,cond, cond2, condi_flag=condi_flag) 
        noise.append(n)
        i = i+len(x)
    noise = torch.cat(noise, dim=0)
    return noise


def model_sample_stDiff_oneV5SP(model, device, dataloader, total_sample, time, is_condi, condi_flag, p1=None, p2=None):
    noise = []
    i = 0
    for   (x, cond, cond2)  in dataloader: 
        x = x.float().to(device)
        cond = cond.float().to(device)
        # cond2 = cond2.long().to(device)
        cond2 = cond2.float().to(device)
        t = torch.from_numpy(np.repeat(time, x.shape[0])).long().to(device)
        # celltype = celltype.to(device)
        if not is_condi:
            n = model(total_sample[i:i+len(x)], t , cond, None,condi_flag=condi_flag) 
        else:
            n = model(total_sample[i:i+len(x)], t, cond, cond2, condi_flag=condi_flag) 
        noise.append(n)
        i = i+len(x)
    noise = torch.cat(noise, dim=0)
    return noise

def ddim_sample_stDiffV4SP(model,
                dataloader,
                noise_scheduler,
                eta = 0,
                mask = None,
                gt = None,
                device=torch.device('cpu'),
                sample_steps = 750,
                num_step=1000,
                sample_shape=(7060, 2000),
                is_condi=False,
                sample_intermediate=200,
                model_pred_type: str = 'noise',
                is_classifier_guidance=False,
                omega=0.1,
                p1 =1,
                p2 =1 ):
    """_summary_
    DDIM sampling for the denoising model used with the latent ODE model.
    Args:
        model (_type_): denoising model
        dataloader (_type_): _description_
        noise_scheduler (_type_): _description_
        mask (_type_, optional): _mask_. Defaults to None.
        gt (_type_, optional): _used to get the part of the data that is not missing_. Defaults to None.
        device (_type_, optional): _device_. Defaults to torch.device('cpu').
        num_step (int, optional): _timestep_. Defaults to 1000.
        sample_shape (tuple, optional): _sample shape_. Defaults to (7060, 2000).
        is_condi (bool, optional): _whether to use condition_. Defaults to False.
        sample_intermediate (int, optional): _early termination_. Defaults to 200.
        model_pred_type (str, optional): _preditc noise or x0_. Defaults to 'noise'.
        is_classifier_guidance (bool, optional): whether to use cfg. Defaults to False.
        omega (float, optional): classifier guidance hyperparameter. Defaults to 0.1.

    Returns:
        _type_: recon_x
    """
    # model.eval()
    x_t = torch.randn(sample_shape[0], sample_shape[1]).to(device)
    timesteps = list(range(num_step))[::-1]  
    mask = torch.tensor(mask).to(device)
    gt = torch.tensor(gt).to(device)
    x_t =  x_t * (1 - mask) + gt * mask
    
    # print(timesteps)
    sample_steps = sample_steps

    # step size for skipping diffusion steps
    jump = num_step // sample_steps
    # timesteps = np.arange(0, num_step, jump)
    # # print(timesteps)
    # timesteps = np.flipud(timesteps)
    # if 0 not in timesteps:
    #     timesteps = np.concatenate((timesteps.astype(np.int64), [0]))
    # print(timesteps)
    
    timesteps = np.arange(0, num_step, (jump)) + 1
    timesteps = np.flipud(np.concatenate(([0], timesteps)))
    timesteps = list(zip(timesteps[:-1], timesteps[1:]))
    
    if sample_intermediate:
        timesteps = timesteps[:sample_intermediate]

    # ts = tqdm(timesteps)
    ts = timesteps
    # for t_idx, (time, time_pre) in enumerate(ts):
    for t_idx, (time, time_pre) in enumerate(ts):
        # ts.set_description_str(desc=f'time: {time}')
        
        # with torch.no_grad():
        model_output = model_sample_stDiff_oneV4SP(model,
                                    device=device,
                                    dataloader=dataloader,
                                    total_sample=x_t,  # x_t
                                    time=time,  # t
                                    is_condi=is_condi,
                                    condi_flag=True,
                                    p1=p1,
                                    p2=p2)
        if is_classifier_guidance:
            model_output_uncondi = model_sample_stDiff_oneV4SP(model,
                                                device=device,
                                                dataloader=dataloader,
                                                total_sample=x_t,
                                                time=time,
                                                is_condi=False,
                                                condi_flag=False,
                                                p1 = 0,
                                                p2 = 0)
            model_output = (1 + omega) * model_output - omega * model_output_uncondi

        # x_{t-1}
        x_t, _ = noise_scheduler.ddim_step(eta,
                                         model_output,  # noise
                                         torch.from_numpy(np.array(time - 1)).long().to(device),
                                         torch.from_numpy(np.array(time_pre)).long().to(device),
                                         x_t,
                                         model_pred_type=model_pred_type)

        if mask is not None:
            x_t = x_t * (1. - mask) + mask * gt  

        if time == 0 and model_pred_type == 'x_start':
            sample = model_output

    recon_x = x_t
    return recon_x

# need
def ddim_sample_stDiff_V5SP(model,
                dataloader,
                noise_scheduler,
                eta = 0,
                mask = None,
                gt = None,
                device=torch.device('cpu'),
                sample_steps = 750,
                num_step=1000,
                sample_shape=(7060, 2000),
                is_condi=False,
                sample_intermediate=200,
                model_pred_type: str = 'noise',
                is_classifier_guidance=False,
                omega=0.1,
                p1=1,
                p2=1):
    """_summary_

    Args:
        model (_type_): denoising model
        dataloader (_type_): _description_
        noise_scheduler (_type_): _description_
        mask (_type_, optional): _mask_. Defaults to None.
        gt (_type_, optional): _used to get the part of the data that is not missing_. Defaults to None.
        device (_type_, optional): _device_. Defaults to torch.device('cpu').
        num_step (int, optional): _timestep_. Defaults to 1000.
        sample_shape (tuple, optional): _sample shape_. Defaults to (7060, 2000).
        is_condi (bool, optional): _whether to use condition_. Defaults to False.
        sample_intermediate (int, optional): _early termination_. Defaults to 200.
        model_pred_type (str, optional): _preditc noise or x0_. Defaults to 'noise'.
        is_classifier_guidance (bool, optional): whether to use cfg. Defaults to False.
        omega (float, optional): classifier guidance hyperparameter. Defaults to 0.1.

    Returns:
        _type_: recon_x
    """
    model.eval()
    x_t = torch.randn(sample_shape[0], sample_shape[1]).to(device)
    timesteps = list(range(num_step))[::-1]  
    mask = torch.tensor(mask).to(device)
    gt = torch.tensor(gt).to(device)
    x_t =  x_t * (1 - mask) + gt * mask
    
    # print(timesteps)
    sample_steps = sample_steps

    # step size for skipping diffusion steps
    jump = num_step // sample_steps
    # timesteps = np.arange(0, num_step, jump)
    # # print(timesteps)
    # timesteps = np.flipud(timesteps)
    # if 0 not in timesteps:
    #     timesteps = np.concatenate((timesteps.astype(np.int64), [0]))
    # print(timesteps)
    
    timesteps = np.arange(0, num_step, (jump)) + 1
    timesteps = np.flipud(np.concatenate(([0], timesteps)))
    timesteps = list(zip(timesteps[:-1], timesteps[1:]))
    
    if sample_intermediate:
        timesteps = timesteps[:sample_intermediate]

    ts = tqdm(timesteps)
    for t_idx, (time, time_pre) in enumerate(ts):
        ts.set_description_str(desc=f'time: {time}')
        with torch.no_grad():
            
            model_output = model_sample_stDiff_oneV5SP(model,
                                        device=device,
                                        dataloader=dataloader,
                                        total_sample=x_t,  # x_t
                                        time=time,  # t
                                        is_condi=is_condi,
                                        condi_flag=True,
                                        p1= p1,
                                        p2= p2)
            if is_classifier_guidance:
                model_output_uncondi = model_sample_stDiff_oneV5SP(model,
                                                    device=device,
                                                    dataloader=dataloader,
                                                    total_sample=x_t,
                                                    time=time,
                                                    is_condi=False,
                                                    condi_flag=False,
                                                    p1=p1,
                                                    p2=p2)
                model_output = (1 + omega) * model_output - omega * model_output_uncondi

        # x_{t-1}
        x_t, _ = noise_scheduler.ddim_step(eta,
                                         model_output,  # noise
                                         torch.from_numpy(np.array(time - 1)).long().to(device),
                                         torch.from_numpy(np.array(time_pre)).long().to(device),
                                         x_t,
                                         model_pred_type=model_pred_type)

        if mask is not None:
            x_t = x_t * (1. - mask) + mask * gt  

        if time == 0 and model_pred_type == 'x_start':
            sample = model_output

    recon_x = x_t.detach().cpu().numpy()
    return recon_x
