from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('registry', '0002_mineru_model_type')]

    operations = [
        migrations.AlterField(
            model_name='modelendpoint', name='model_type',
            field=models.CharField(max_length=20, choices=[
                ('embedding', 'Embedding'), ('llm', 'LLM'), ('vlm', 'VLM'), ('reranker', 'Reranker'),
                ('stt', 'Speech-to-text'), ('diarization', 'Speaker diarization'), ('colpali', 'ColPali'),
                ('mineru', 'MinerU'), ('tts', 'Text-to-speech'), ('clip', 'CLIP'), ('other', 'Other')]),
        ),
    ]
