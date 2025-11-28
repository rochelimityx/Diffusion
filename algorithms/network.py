import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):#让模型具备顺序感
    def __init__(self,num_hiddens,max_seq_len,device):
        super(PositionalEncoding,self).__init__()
        assert num_hiddens%2==0
        self.P=torch.zeros((max_seq_len,num_hiddens))
        #广播规则：缺的前面补1；然后从最后一位开始比较，要么相等，其中是1可以兼容
        X=torch.arange(max_seq_len,dtype=torch.float32).reshape(-1,1)/torch.pow(10000,torch.arange(0,num_hiddens,2,dtype=torch.float32)/num_hiddens)
        self.P[:,0::2]=torch.sin(X)
        self.P[:,1::2]=torch.cos(X)
        self.P=self.P.to(device)

    def forward(self,t):
        return self.P[t]



class UnetBlock(nn.Module):
    def __init__(self,normalized_shape,input_channels,num_channels,residual=False):
        super(UnetBlock,self).__init__()
        self.ln=nn.LayerNorm(normalized_shape)
        self.conv1=nn.Conv2d(input_channels,num_channels,3,1,1)
        self.conv2=nn.Conv2d(num_channels,num_channels,3,1,1)
        self.residual=residual
        if residual:
            if input_channels==num_channels:
                self.conv3=nn.Identity()
            else:
                self.conv3=nn.Conv2d(input_channels,num_channels,1)
    def forward(self,X):
        Y=self.ln(X)
        Y=F.relu(self.conv1(Y))
        Y=self.conv2(Y)
        if self.residual:
            X=self.conv3(X)
            Y+=X
        return F.relu(Y)



class UNet(nn.Module):#这是一个带有时间/步长条件（t）的UNet风格编码器；常用于扩散模型 / 时间条件化的图像生成或去噪任务
    def __init__(self,n_steps,channels,pe_dim,device,residual=False):
        super(UNet,self).__init__()
        C,H,W=(1,28,28)
        num_layers=len(channels)
        Hs=[H]
        Ws=[W]
        # cH=H,cW=W#TypeError('cannot unpack non-iterable int object')不能写成这样，这是C语言的格式
        cH,cW=H,W
        for i in range(num_layers-1):
            cH//=2
            cW//=2
            Hs.append(cH)
            Ws.append(cW)



        self.pe=PositionalEncoding(pe_dim,n_steps,device)#把时间步t映射成为pe_dim维向量
        in_channels=C
        self.pe_linear_en=nn.ModuleList()
        self.encoders=nn.ModuleList()
        self.downs=nn.ModuleList()
        self.pe_linear_de=nn.ModuleList()
        self.ups=nn.ModuleList()
        self.decoders=nn.ModuleList()


        for channel,cH,cW in zip(channels[0:-1],Hs[0:-1],Ws[0:-1]):
            self.pe_linear_en.append(nn.Sequential(nn.Linear(pe_dim,in_channels),nn.ReLU(),
                                                   nn.Linear(in_channels,in_channels)))

            self.encoders.append(nn.Sequential(UnetBlock((in_channels,cH,cW),in_channels,channel,residual),
                                               UnetBlock((channel,cH,cW),channel,channel,residual)))#只改变了通道数
            
            self.downs.append(nn.Sequential(nn.Conv2d(channel,channel,kernel_size=2,stride=2)))#宽高减半下采样
            in_channels=channel

        self.pe_mid=nn.Linear(pe_dim,in_channels)
        channel=channels[-1]
        self.mid=nn.Sequential(UnetBlock((in_channels,Hs[-1],Ws[-1]),in_channels,channel,residual),
                               UnetBlock((channel,Hs[-1],Ws[-1]),channel,channel,residual))
        in_channels=channel
        for channel,cH,cW in zip(channels[-2::-1],Hs[-2::-1],Ws[-2::-1]):
            self.pe_linear_de.append(nn.Linear(pe_dim,in_channels))
            self.ups.append(nn.ConvTranspose2d(in_channels,channel,kernel_size=2,stride=2))
            self.decoders.append(nn.Sequential(UnetBlock((channel*2,cH,cW),channel*2,channel,residual),
                                 UnetBlock((channel,cH,cW),channel,channel,residual)))
            in_channels=channel

        self.conv_out=nn.Conv2d(in_channels,C,kernel_size=3,stride=1,padding=1)#值改变通道数，不改变分辨率

    def forward(self,x,t):
        n=t.shape[0]
        t=self.pe(t)
        encoder_outputs=[]
        for pe_linear,encoder,down in zip(self.pe_linear_en,self.encoders,self.downs):
            pe=pe_linear(t).reshape(n,-1,1,1)
            x=encoder(x+pe)
            encoder_outputs.append(x)
            x=down(x)
        pe=self.pe_mid(t).reshape(n,-1,1,1)
        x=self.mid(x+pe)
        for pe_linear,decoder,up,encoder_output in zip(self.pe_linear_de,self.decoders,self.ups,encoder_outputs[::-1]):
            pe=pe_linear(t).reshape(n,-1,1,1)
            x=up(x)#通道改变，宽高乘2；注意：前面的encoders中，每一层的宽高都是前一层的一半

            pad_x=encoder_output.shape[2]-x.shape[2]#按道理encoder_output是和x是一样的高宽吧
            pad_y=encoder_output.shape[3]-x.shape[3]
            x=F.pad(x,(pad_x//2,pad_x-pad_x//2,pad_y,pad_y//2))#将上采样后的特征图x的大小补齐，使他精确匹配encoder的skip特征图大小，从而能成功concat

            x=torch.cat((encoder_output,x),dim=1)#输入到decoder中的是两倍通道数
            x=decoder(x+pe)
        x=self.conv_out(x)
        return x
    







