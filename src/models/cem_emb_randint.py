import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.metrics import Task_Accuracy, Concept_Accuracy
from src.utilities import get_intervened_concepts_predictions
from torchvision.models import resnet34

class ConceptEmbeddingModel_Emb_RandInt(pl.LightningModule):
    def __init__(
            self,
            in_features,
            n_concepts,
            emb_size,
            n_classes,
            task_penalty,
            p_int_train=0.25,
            train_backbone=False
    ):
        super().__init__()
        self.emb_size = emb_size
        self.task_penalty = task_penalty
        self.p_int_train = p_int_train
        self.n_classes = n_classes
        self.n_concepts = n_concepts
        self.has_concepts = True
        self.task_metric = Task_Accuracy()
        self.concept_metric = Concept_Accuracy()

        # Initialize learnable concept prototypes using normal distribution
        self.prototype_emb_pos = nn.Parameter(torch.randn(n_concepts, emb_size))
        self.prototype_emb_neg = nn.Parameter(torch.randn(n_concepts, emb_size))


        self.concept_context_generators = torch.nn.ModuleList()
        for i in range(self.n_concepts):
            self.concept_context_generators.append(torch.nn.Sequential(
                torch.nn.Linear(in_features, 2 * emb_size),
                torch.nn.LeakyReLU(),
            ))
        self.concept_prob_predictor = torch.nn.Sequential(
            torch.nn.Linear(2 * emb_size, 1),
            torch.nn.Sigmoid(),
        )

       # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.emb_size*self.n_concepts, self.n_concepts),
            nn.ReLU(),
            nn.Linear(self.n_concepts, self.n_classes)
        )

        self.train_backbone = train_backbone
        if self.train_backbone:
            self.setup_backbone()

    def setup_backbone(self):
        self.backbone = resnet34(pretrained=True)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        # freeze all the layers except the last one
        for param in self.backbone.parameters():
            param.requires_grad = True
        # Unfreeze the last layer
        #for param in self.backbone[-2].parameters():
        #    param.requires_grad = True
        #for param in self.backbone[-1].parameters():
        #    param.requires_grad = True
        print('Backbone setup done!')

    def apply_intervention(self, c_pred, c_int, c_emb, concept_idx):
        c_int = c_int.unsqueeze(-1).expand(-1, -1, self.prototype_emb_pos.shape[-1]).int()
        cloned_c_pred = c_pred.detach().clone().unsqueeze(-1).expand(-1, -1, self.prototype_emb_pos.shape[-1])
        cloned_c_pred = torch.where(cloned_c_pred>0.5,1,0)
        prototype_emb = cloned_c_pred * self.prototype_emb_pos[None, concept_idx, :] + (1 - cloned_c_pred) * self.prototype_emb_neg[None, concept_idx, :]
        prototype_emb = prototype_emb.squeeze()
        c_int = c_int.squeeze()
        int_emb = c_int * prototype_emb + (1 - c_int) * c_emb
        return int_emb
    
    def forward(self, x, c, noise=None, p_int=None):
        if self.train_backbone:
            x = self.backbone(x)
            x = x.flatten(start_dim=1)
        if noise!=None:
            eps = torch.randn_like(x)
            x = eps * noise + x * (1-noise)
        p_int = self.p_int_train if self.training else p_int
        c_emb_list, c_pred_list = [], []
        for i, context_gen in enumerate(self.concept_context_generators):
            context = context_gen(x)
            c_pred = self.concept_prob_predictor(context)
            c_pred_list.append(c_pred)

            # Standard CEM mixture, using the predicted probability
            context_pos = context[:, :self.emb_size]
            context_neg = context[:, self.emb_size:]
            c_emb = context_pos * c_pred + context_neg * (1 - c_pred)

            # RandInt: swap the whole embedding for the global one
            if p_int is not None:
                int_mask, c_int = get_intervened_concepts_predictions(
                    c_pred, c[:, i].unsqueeze(-1), p_int, True, self.training)
                c_emb = self.apply_intervention(c_int, int_mask, c_emb, i)

            c_emb_list.append(c_emb.unsqueeze(1))
        c_embs = torch.cat(c_emb_list, axis=1)
        c_preds = torch.cat(c_pred_list, axis=1)
        y_hat = self.classifier(c_embs.flatten(start_dim=1))
        return c_preds, y_hat, c_embs

    def step(self, batch, batch_idx, noise=None, p_int=None):
        x, c, y = batch
        c_pred, y_hat, c_embs = self.forward(x, c, noise, p_int)
        task_loss = F.cross_entropy(y_hat, y.long())
        concept_loss = 0
        for i in range(c.shape[1]):
            concept_loss += F.binary_cross_entropy(c_pred[:,i], c[:,i])
        concept_loss /= c.shape[1]
        loss = concept_loss + task_loss * self.task_penalty
        return loss, task_loss, concept_loss, c, y, c_pred, y_hat, c_embs

    def training_step(self, batch, batch_idx):
        loss, task_loss, concept_loss, _, _, _, _, _ = self.step(batch, batch_idx)
        self.log('train_task_loss', task_loss*self.task_penalty)
        self.log('train_concept_loss', concept_loss)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, task_loss, concept_loss, _, _, _, _, _ = self.step(batch, batch_idx)
        self.log('val_task_loss', task_loss*self.task_penalty)
        self.log('val_concept_loss', concept_loss)
        self.log('val_loss', loss)
        return loss

    def test_step(self, batch, batch_idx):
        loss, task_loss, concept_loss, c, y, c_pred, y_hat, _ = self.step(batch, batch_idx)

        task_acc = self.task_metric(y_hat, y)
        self.log('test_task_acc', task_acc)

        concept_acc = self.concept_metric(c_pred, c)
        self.log('test_concept_acc', concept_acc)
        return loss
    
    def configure_optimizers(self):
        return [self.optimizer], [self.scheduler]
    

