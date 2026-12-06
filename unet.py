import torch
import torch.nn as nn
import torch.nn.functional as F



class DoubleConv(nn.Module):

    def __init__(self, in_ch, out_ch):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            )

        )


    def forward(self,x):

        return self.conv(x)




class UNetProto(nn.Module):

    def __init__(self):

        super().__init__()


        # Encoder

        self.down1 = DoubleConv(
            3,
            64
        )

        self.pool1 = nn.MaxPool2d(
            2
        )


        self.down2 = DoubleConv(
            64,
            128
        )

        self.pool2 = nn.MaxPool2d(
            2
        )


        # Encoder deepest feature

        self.bridge = DoubleConv(
            128,
            256
        )



        # Decoder


        self.up1 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )


        self.conv1 = DoubleConv(
            256,
            128
        )



        self.up2 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )


        self.conv2 = DoubleConv(
            128,
            64
        )



        # segmentation head

        self.out = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )



    def forward(self,x):


        ################################
        # Encoder
        ################################


        d1 = self.down1(x)


        p1 = self.pool1(
            d1
        )


        d2 = self.down2(
            p1
        )


        p2 = self.pool2(
            d2
        )


        bridge = self.bridge(
            p2
        )



        ################################
        # Prototype Feature
        ################################


        feature = F.adaptive_avg_pool2d(

            bridge,

            (1,1)

        )


        feature = feature.view(

            feature.size(0),

            -1

        )


        ################################
        # Decoder
        ################################


        up1 = self.up1(
            bridge
        )


        up1 = torch.cat(

            [
                up1,
                d2
            ],

            dim=1

        )


        up1 = self.conv1(
            up1
        )



        up2 = self.up2(
            up1
        )


        up2 = torch.cat(

            [
                up2,
                d1
            ],

            dim=1

        )


        up2 = self.conv2(
            up2
        )



        ################################
        # Output mask
        ################################


        out = self.out(
            up2
        )


        return out, feature