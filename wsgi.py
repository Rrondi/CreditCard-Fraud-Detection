"""WSGI entry point for gunicorn / AWS Elastic Beanstalk."""

from web.app import create_app

application = create_app()
