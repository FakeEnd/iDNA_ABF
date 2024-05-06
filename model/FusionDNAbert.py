import torch
import torch.nn as nn

from model import DNAbert

'''bert Fusion 模型'''
class FusionBERT(nn.Module):
    def __init__(self, config):
        super(FusionBERT, self).__init__()
        self.config = config

        self.config.kmer = self.config.kmers[0]
        self.bertone = DNAbert.BERT(self.config)

        self.config.kmer = self.config.kmers[1]
        self.berttwo = DNAbert.BERT(self.config)

        '''
        new version should use nn.Parameter to initialize the parameters
        '''
        self.Ws = nn.Parameter(torch.randn(1, 768).cuda(), requires_grad=True)
        self.Wh = nn.Parameter(torch.randn(1, 768).cuda(), requires_grad=True)
        # self.Ws = torch.randn(1, 768).cuda()
        # self.Wh = torch.randn(1, 768).cuda()

        self.classification = nn.Sequential(
            nn.Linear(768, 20),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(20, 2)
        )

    def index2seq(self, index):
        index2char = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}
        seq_list = []
        for i in index:
            seq = ''.join([index2char[j.item()] for j in i])
            seq_list.append(seq)
        return seq_list

    def forward(self, index):
        seqs = self.index2seq(index)
        # print(seqs)
        representationX = self.bertone(seqs)
        representationY = self.berttwo(seqs)

        # print(representationX)
        # print(representationY)

        F = torch.sigmoid(self.Ws * representationX + self.Wh * representationY)

        # print(F)
        representation = F * representationX + (1 - F) * representationY

        # representation = torch.cat((representationX, representationY), dim=1)
        # representation = representationX * representationY
        # print(representation)

        output = self.classification(representation)

        return output, representation
