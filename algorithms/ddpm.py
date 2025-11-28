import torch

class DDPM(object):
    def __init__(self,device,n_steps,min_beta,max_beta):
        betas=torch.linspace(min_beta,max_beta,n_steps).to(device)
        alphas=1-betas
        alpha_bars=torch.empty_like(alphas)
        product=1
        for i,alpha in enumerate(alphas):
            product*=alpha
            alpha_bars[i]=product
        self.betas=betas
        self.n_steps=n_steps
        self.alphas=alphas
        self.alpha_bars=alpha_bars
    

    def sample_forward(self,x,t,eps=None):            # t可以是一个batch传入的
        alpha_bar=self.alpha_bars[t].reshape(-1,1,1,1)
        if eps is None:
            eps=torch.randn_like(x)
        # print(x.shape,eps.shape)
        res=torch.sqrt(alpha_bar)*x+torch.sqrt(1-alpha_bar)*eps
        return res
    

    def sample_backward(self,imge_shape,net,device,simple_var=True):# ??由于扩散模型的目标是学习 “从噪声还原到训练数据分布”，因此反向采样最终生成的x_0会自然逼近训练数据的分布范围（即[−1,1]）??
        x=torch.randn(imge_shape).to(device)#随机生成纯噪声x（即x_T)
        net=net.to(device)
        for t in range(self.n_steps-1,-1,-1):
            x=self.sample_backward_step(x,t,net,simple_var)
        return x #复原成的x_0；完成图像的反向生成

    def sample_backward_step(self,x_t,t,net,simple_var=True):
        n=x_t.shape[0]
        t_tensor=torch.tensor([t]*n,dtype=torch.long).to(x_t.device).unsqueeze(1)#在指定位置插入一个维度
        eps=net(x_t,t_tensor)
        if t==0:
            noise=0
        else:
            if simple_var:
                var=self.betas[t]
            else:
                var=(1-self.alpha_bars[t-1])/(1-self.alpha_bars[t])*self.betas[t]
            z=torch.randn_like(x_t)
            sigma_t=torch.sqrt(var)
            noise=sigma_t*z
        x_tminus1=1/torch.sqrt(self.alphas[t])*(x_t-(1-self.alphas[t])/torch.sqrt(1-self.alpha_bars[t])*eps)+noise

        return x_tminus1
    
                
