from pathlib import Path


class StudentEngine:
    def __init__(self, folder, device='auto', kind='cnn_lstm'):
        import torch
        from student_reference import CaptionStudent, preprocess_image, decode_student
        self.torch=torch
        self.preprocess=preprocess_image
        self.decode=decode_student
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        torch.set_num_threads(min(4,torch.get_num_threads()))
        state=torch.load(Path(folder)/'best.pt',map_location='cpu',weights_only=True)
        expected='distilled' if kind=='distillation' else 'scratch'
        if state.get('kind')!=expected:
            raise ValueError('Le checkpoint doit être de type '+expected+' ; reçu '+str(state.get('kind')))
        config=state['config']
        if config.get('architecture')!='cnn5_lstm_v1':raise ValueError('Architecture étudiante non prise en charge.')
        self.model=CaptionStudent(config['n_vocab'],config['hidden']).to(self.device)
        self.model.load_state_dict(state['model'],strict=True)
        self.model.eval().requires_grad_(False)
        self.inverse={v:k for k,v in state['vocab'].items()}
        self.max_len=config['max_len']
        self.model_name=('CNN-LSTM distillé' if kind=='distillation' else 'CNN-LSTM from scratch')+' — epoch '+str(state.get('epoch','?'))

    def caption(self, image):
        with self.torch.inference_mode():
            x=self.preprocess(image).unsqueeze(0).to(self.device)
            return self.decode(self.model.generate(x,max_len=self.max_len)[0],self.inverse)
