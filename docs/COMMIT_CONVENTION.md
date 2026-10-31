# Padrão de commits — Name That LLM

Este projeto utiliza uma convenção baseada em **Conventional Commits**.

## Formato

```text
tipo(escopo): descrição curta
```

- **tipo:** natureza da alteração.
- **escopo:** área do projeto afetada.
- **descrição:** ação realizada, em inglês, com letras minúsculas.

## Tipos permitidos

| Tipo | Quando usar |
|---|---|
| `feat` | Nova funcionalidade |
| `fix` | Correção de erro |
| `refactor` | Reorganização do código sem mudar seu comportamento |
| `docs` | Documentação |
| `test` | Testes automatizados |
| `chore` | Manutenção e configuração do projeto |
| `perf` | Melhoria de desempenho |
| `experiment` | Experimentos de machine learning |

`experiment` é uma extensão adotada neste projeto; não faz parte dos tipos oficiais do Conventional Commits.

## Escopos sugeridos

`data`, `eda`, `validation`, `features`, `model`, `training`, `metrics`, `experiments`, `pipeline`, `submission`, `tests`, `docs`, `deps`.

Use o escopo mais específico que represente a mudança. Se ela afetar várias áreas sem uma principal, o escopo pode ser omitido.

## Exemplos

```text
feat(validation): implement grouped cross-validation
fix(validation): validate persisted fold assignments
test(validation): verify prompt separation
chore(deps): add requirements.txt
experiment(baseline): evaluate character tf-idf
docs(experiments): document baseline results
refactor(pipeline): modularize model evaluation
perf(features): reduce sparse matrix memory usage
feat(submission): generate kaggle submission file
```

## Regras

1. Faça commits pequenos, cada um representando uma mudança lógica.
2. Escreva as mensagens em inglês e em letras minúsculas.
3. Comece a descrição com um verbo, como `add`, `implement`, `fix`, `update`, `remove` ou `refactor`.
4. Evite mensagens vagas, como `update files`, `changes` ou `fix bugs`.
5. Não misture alterações sem relação no mesmo commit.
6. Peça ao Codex uma sugestão de mensagem ao concluir uma tarefa, mas revise e crie o commit manualmente.

## Checklist rápido

- [ ] O tipo representa corretamente a mudança?
- [ ] O escopo identifica a área afetada?
- [ ] A descrição é curta e específica?
- [ ] O commit contém uma única mudança lógica?
