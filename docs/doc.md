# Recognize Cats CNN — Documentação do Projeto

> Reconhecimento de gatos com Redes Neurais Convolucionais (CNN)

| Campo | Valor |
|---|---|
| Dataset | 164 imagens (53 nininha, 60 diego, 51 bolota) |
| Framework | PyTorch |
| Acurácia final | 88% no conjunto de teste |
| Arquitetura | CNN própria com 3 blocos convolucionais |
| Parâmetros treináveis | ~102.147 |

---

## 1. Visão Geral do Projeto

O objetivo do projeto é criar uma CNN (Rede Neural Convolucional) capaz de reconhecer três gatos — Nininha, Diego e Bolota — a partir de fotos. O modelo foi construído do zero em PyTorch, sem utilizar modelos pré-treinados, e passou por diversas iterações até atingir 88% de acurácia.

### Os gatos

| Nome | Quantidade de fotos |
|---|---|
| Nininha | 53 fotos |
| Diego | 60 fotos |
| Bolota | 51 fotos |
| **Total** | **164 fotos** |

As imagens foram organizadas em pastas dentro do diretório `cats/`, uma pasta por gato. O balanceamento entre as classes é importante para que o modelo não aprenda a favorecer um gato específico.

---

## 2. Pré-processamento das Imagens

### Por que pré-processar?

As imagens vêm em tamanhos diferentes, formatos diferentes e com variações de brilho e cor. A CNN precisa receber entradas padronizadas — todas do mesmo tamanho e na mesma escala de valores.

### Transform de treino (com augmentation)

```python
transform_train = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])
```

| Operação | Motivo |
|---|---|
| `Resize(120, 120)` | Padroniza o tamanho de todas as imagens |
| `RandomHorizontalFlip()` | Espelha a foto horizontalmente com 50% de chance — cria variações artificiais |
| `RandomRotation(15)` | Rotaciona até 15 graus — o modelo aprende independente do ângulo |
| `ColorJitter(...)` | Varia brilho e contraste — o modelo aprende independente da iluminação |
| `ToTensor()` | Converte a imagem PIL em tensor PyTorch com valores entre 0 e 1 |
| `Normalize([0.5,...], [0.5,...])` | Centraliza os valores em torno de 0, entre -1 e 1 |

### Transform de teste (sem augmentation)

O transform de teste é idêntico ao de treino, mas sem as operações aleatórias (Flip, Rotation, ColorJitter). Isso garante que a avaliação use imagens reais, sem distorções artificiais — simulando o uso real do modelo.

### Data Augmentation — por que é importante

Com apenas 164 fotos, a CNN não tem dados suficientes para aprender bem. O Data Augmentation resolve isso criando versões modificadas das fotos durante o treino. O modelo vê variações diferentes a cada época, o que equivale a ter muito mais dados e reduz o overfitting.

### RGB vs Grayscale

As imagens são carregadas em RGB (3 canais: vermelho, verde, azul). Inicialmente o projeto usava grayscale (1 canal), mas a cor é importante para distinguir os gatos — pelagem, tonalidade — e a mudança para RGB melhorou os resultados.

---

## 3. Arquitetura da CNN

### Definição da classe

```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.relu    = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.4)
        self.gap     = nn.AdaptiveAvgPool2d(1)
        self.linear1 = nn.Linear(128, 64)
        self.linear2 = nn.Linear(64, 3)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # 120→60
        x = self.maxpool(self.relu(self.bn2(self.conv2(x))))  # 60→30
        x = self.maxpool(self.relu(self.bn3(self.conv3(x))))  # 30→15
        x = self.gap(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x
```

### Fluxo de dados pelo forward()

| Camada | Tensor entrada → saída | O que faz |
|---|---|---|
| Entrada | `[1, 3, 120, 120]` | Foto RGB de 120×120px |
| Conv1 + BN1 + ReLU | `[1, 3, 120, 120] → [1, 32, 120, 120]` | 32 kernels detectam bordas e texturas |
| MaxPool | `[1, 32, 120, 120] → [1, 32, 60, 60]` | Reduz pela metade |
| Conv2 + BN2 + ReLU | `[1, 32, 60, 60] → [1, 64, 60, 60]` | 64 kernels detectam formas |
| MaxPool | `[1, 64, 60, 60] → [1, 64, 30, 30]` | Reduz pela metade |
| Conv3 + BN3 + ReLU | `[1, 64, 30, 30] → [1, 128, 30, 30]` | 128 kernels detectam estruturas complexas |
| MaxPool | `[1, 128, 30, 30] → [1, 128, 15, 15]` | Reduz pela metade |
| GAP | `[1, 128, 15, 15] → [1, 128]` | Média de cada canal — resume tudo |
| Dropout(0.4) | — | Zera 40% dos neurônios aleatoriamente |
| Linear1 + ReLU | `[1, 128] → [1, 64]` | Combina padrões |
| Dropout(0.4) | — | Zera 40% novamente |
| Linear2 | `[1, 64] → [1, 3]` | Pontuação para nininha, diego, bolota |

### Componentes explicados

**Conv2d — Convolução**
Uma janelinha (kernel) 3×3 desliza por toda a imagem multiplicando os pixels pelos pesos e somando. Cada kernel aprende a detectar um padrão diferente. O `padding=1` mantém o tamanho original após a convolução. O número de `out_channels` define quantos kernels diferentes são aplicados — 32, 64 e 128 progressivamente, pois os padrões ficam mais complexos a cada camada.

**BatchNorm2d — Normalização em lote**
Após a convolução, normaliza os valores de cada canal: subtrai a média e divide pelo desvio padrão. O resultado são valores centrados em torno de 0, o que estabiliza o treino e permite usar learning rates maiores sem perda de convergência.

**ReLU — Função de ativação**
Zera todos os valores negativos, mantendo os positivos. Sem o ReLU, a rede seria uma sequência de operações lineares — incapaz de aprender padrões complexos.

**MaxPool2d — Pooling máximo**
Divide a imagem em janelas de 2×2 e guarda apenas o maior valor de cada janela. Reduz o tamanho pela metade (120→60→30→15px), tornando o modelo mais eficiente e menos sensível à posição exata dos padrões.

**Dropout — Regularização**
Durante o treino, desativa aleatoriamente 40% dos neurônios. Isso impede que o modelo memorize o conjunto de treino. Durante o teste (`model.eval()`), o dropout é desligado automaticamente.

**AdaptiveAvgPool2d (GAP) — Global Average Pooling**
Tira a média de todo o feature map de cada canal. Transforma `[128, 15, 15]` em `[128]` — um número por canal. Muito mais eficiente que o flatten tradicional (que geraria 28.800 entradas na camada linear).

### Tamanho do modelo

| Métrica | Valor |
|---|---|
| Total de neurônios | ~806.595 (valores calculados no forward pass) |
| Total de parâmetros treináveis | ~102.147 (pesos aprendidos) |
| Comparação — MobileNetV2 | 3.400.000 parâmetros |
| Comparação — ResNet50 | 25.000.000 parâmetros |

---

## 4. Processo de Treino

### Configuração

| Parâmetro | Valor e motivo |
|---|---|
| Função de perda | `CrossEntropyLoss` — padrão para classificação multiclasse |
| Otimizador | `Adam` com `lr=0.0001` — adaptativo, converge bem com poucos dados |
| Learning rate | `0.0001` — conservador, evita instabilidade no treino |
| Épocas máximas | 2000 — o early stop interrompe antes se necessário |
| Avaliação | A cada 50 épocas |

### Loop de treino

```python
model.train()
optimizer.zero_grad()            # zera gradientes do passo anterior
saida = model(X_train)           # forward pass
loss = criterion(saida, y_train) # calcula o erro
loss.backward()                  # backpropagation — calcula gradientes
optimizer.step()                 # atualiza os pesos
```

Cada época passa todas as 131 imagens de treino pelo modelo, calcula o erro e atualiza os pesos. O processo se repete até o early stop interromper.

### Early Stopping

O Early Stopping monitora o loss no conjunto de teste a cada 50 épocas. Quando o loss de teste não melhora por 20 avaliações seguidas (1.000 épocas), o treino é interrompido e o modelo do melhor momento é restaurado via `torch.load('melhor_modelo.pth')`.

Isso evita o overfitting — o modelo é salvo no ponto ótimo antes de começar a memorizar o treino.

### Divisão dos dados

| Conjunto | Tamanho | Uso |
|---|---|---|
| Treino | 131 imagens (80%) | O modelo aprende com esses dados |
| Teste | 33 imagens (20%) | Avalia se o modelo generaliza |

A divisão é feita após embaralhar o dataset com `random.seed(42)` — a semente fixa garante reprodutibilidade.

---

## 5. Problemas Encontrados e Soluções

### Erros de código

| Erro | Causa | Solução |
|---|---|---|
| `AttributeError: aCompose` | Digitação errada | Corrigir para `transforms.Compose` |
| `expected 3 channels, got 1` | Imagem em grayscale, CNN esperava RGB | Mudar `.convert('L')` para `.convert('RGB')` |
| `shapes cannot be multiplied` | Tamanho do linear errado após flatten | Calcular tamanho correto ou usar GAP |
| `x.flatten()` vs `x.flatten(1)` | `flatten()` achata o batch todo | Usar `flatten(1)` para preservar dimensão do batch |

### Problemas de aprendizado

| Problema | Sintoma | Solução aplicada |
|---|---|---|
| Overfitting | Loss treino cai, loss teste sobe | BatchNorm + Dropout + Augmentation + Early Stop |
| Modelo simples demais | Acurácia travada em ~70% | 3 blocos conv em vez de 2, e GAP |
| Transform igual para treino e teste | Teste recebia imagens com augmentation | Separou `transform_train` e `transform_test` |
| Avaliação usava modelo errado | Carregava último modelo em vez do melhor | Adicionou `torch.load('melhor_modelo.pth')` |
| Diego vs Nininha confundidos | Maioria dos erros entre esses dois | Fotos mais diversas + mais dados do Diego |

---

## 6. Resultados

### Evolução da acurácia

| Versão | Acurácia | O que mudou |
|---|---|---|
| CNN simples (grayscale, 1 conv) | 69% | Versão inicial com flatten gigante |
| CNN com dropout | 76% | Adicionou dropout e segunda camada conv |
| CNN própria + augmentation | **88%** | 3 blocos conv, BatchNorm, GAP, transforms separados |

### Resultado final

| Métrica | Valor |
|---|---|
| Acurácia no teste | 88% (29 de 33 imagens corretas) |
| Acurácia — Bolota | 100% (sem erros) |
| Acurácia — Nininha | ~85% |
| Acurácia — Diego | ~80% |
| Erros restantes | Confusão entre Diego e Nininha (4 erros) |

### Análise dos erros

Os 4 erros restantes são todos entre Diego e Nininha. Bolota é reconhecido com 100% de acerto. A causa provável é que as fotos de Diego e Nininha têm poses e iluminações similares entre si. Para melhorar, é necessário adicionar fotos com variações maiores para esses dois gatos.

---

## 7. Como Usar o Modelo

### Treinar do zero

1. Execute todas as células do arquivo `recognize-cats-cnn.ipynb` em ordem
2. O treino para automaticamente via early stop
3. O melhor modelo é salvo em `melhor_modelo.pth`

### Testar uma foto nova

1. Abra o arquivo `predict.ipynb`
2. Altere a variável `FOTO` com o caminho da imagem
3. Execute as células — o modelo mostra o gato previsto e a confiança de cada classe

### Estrutura de arquivos esperada

```
projeto/
  cats/
    nininha/   ← fotos da Nininha
    diego/     ← fotos do Diego
    bolota/    ← fotos da Bolota
  recognize-cats-cnn.ipynb
  predict.ipynb
  melhor_modelo.pth  ← gerado após o treino
```

---

## 8. Próximos Passos

- Adicionar mais fotos de Diego e Nininha em poses e iluminações variadas para resolver a confusão entre eles
- Implementar o learning rate scheduler (`ReduceLROnPlateau`) para diminuir o lr automaticamente quando o loss estagnar
- Testar com imagens de câmera ao vivo usando OpenCV
- Exportar o modelo para ONNX para uso em aplicações fora do PyTorch
- Com 150+ fotos por gato, tentar uma arquitetura maior (64 → 128 → 256 canais)